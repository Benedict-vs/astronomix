"""
Measure how far the golden comparisons of ``pytests/port`` are from their CPU references on this backend.

The first full run of the suite on a GPU (one H200, commit 3b45af76) failed in 35 tests that compare with values
stored from a CPU. This script rebuilds the quantities of those tests with the tests' own case builders and golden
files, and writes the size of every difference to one JSON, together with what is needed to tell rounding from a
defect:

* ``wind``: the CGOLS wind source and the stage hook against the fork's (``test_cgols_wind_golden.py``), per variable;
  the source formula operation by operation, on this backend and on the CPU of the same process (``steps``: the
  whole chain on each backend, and each operation alone on the CPU's inputs); the time-step limit and the full steps.
* ``cooling_upstream``: the update with upstream's options against upstream's stored results; the distribution of the
  deviation, with upstream's own response to one ulp in the density next to it, upstream's module itself on this
  backend (from the git object, if there is one), and the residual of the backward-Euler equation in float64.
* ``cooling_main``: the model-B cases and limits against the fork's.
* ``cooling_kernel``: the Pallas kernel against the native loop, and that the kernel ran (calls of its entry points
  and the ``pallas_call`` in the jaxpr).
* ``emission``: every array of ``test_emission_golden.py`` that differs.
* ``radius``: ``helper_data.r`` built from the axes, from the meshgrid and in the jitted (sharded) build, and what
  its users (the masks and weights of the winds) make of the difference.
* ``chemistry`` (needs the chemistry interpreter with diffrax; the kernel cases also gradsolve and warp-lang; skipped
  without them): the goldens of ``test_chemistry_port.py``. The species transport operation by operation against the
  CPU of the same process, in units of the last place, of the largest value of the species and of the response of the
  CPU itself to an input that moves by one ulp; the precision of every input and of the compiled program; the
  reactions in units of the solver's error test, next to the solver's own error; the step and the clock per variable.
* ``chemistry_boundary`` (needs diffrax): the open-boundary runs of ``test_chemistry_ghost_cells.py``: the fork's four
  layers against the golden, and the layers the port sets against four more.
* ``not_run_on_one_gpu``: the one-device parts of bit-for-bit comparisons in tests that need four devices or are
  marked slow, which therefore did not run on the one GPU.

Runs on whatever backend JAX picks; on the CPU the goldens of the wind sources, the fork's cooling and the emission
must come out bit for bit.

    python port/gpu_diag/measure_gpu_goldens.py --out FILE
"""

# general
import argparse
import json
import os
import subprocess
import sys
import time as clock
import traceback
import types

REPOSITORY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TESTS = os.path.join(REPOSITORY, "pytests", "port")
sys.path[:0] = [REPOSITORY, TESTS]

# numerics
import numpy as np  # noqa: E402

# jax
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax.extend import core as jax_core  # noqa: E402

FRACTION_LEVELS = (0.0, 1e-6, 1e-5, 2e-5, 1e-4, 1e-3, 1e-2)


# -------------------------------------------------------------
# ======================= ↓ Comparisons ↓ =====================
# -------------------------------------------------------------


def compare(value, reference):
    """The size of the difference of two arrays (see the module docstring of the tests for the units)."""
    value, reference = np.asarray(value), np.asarray(reference)
    result = {"dtype": str(value.dtype), "shape": list(value.shape)}
    if value.dtype != reference.dtype or value.shape != reference.shape:
        return {**result, "mismatch": f"reference is {reference.dtype}{reference.shape}"}
    if value.dtype.kind != "f":
        return {**result, "identical": bool(np.array_equal(value, reference))}
    result["identical"] = bool(np.array_equal(value, reference, equal_nan=True))
    finite = np.isfinite(reference)
    result["same_non_finite"] = bool(
        np.array_equal(value[~finite], reference[~finite], equal_nan=True) and np.all(np.isfinite(value[finite]))
    )
    if result["identical"] or not finite.any():
        return result
    exact, ref = value[finite].astype(np.float64), reference[finite].astype(np.float64)
    difference = np.abs(exact - ref)
    scale = float(np.max(np.abs(ref)))
    large = np.abs(ref) > 1e-3 * scale
    spacing = np.spacing(np.abs(reference[finite])).astype(np.float64)
    result.update(
        max_abs_difference=float(difference.max()),
        max_abs_reference=scale,
        difference_over_max=float(difference.max() / scale) if scale else None,
        max_relative_where_large=float((difference[large] / np.abs(ref[large])).max()) if large.any() else None,
        max_ulps=float((difference / spacing).max()),
        fraction_different=float(np.mean(difference > 0)),
    )
    return result


def distribution(value, reference):
    """The distribution of ``|value / reference - 1|``."""
    relative = np.abs(np.asarray(value, np.float64) / np.asarray(reference, np.float64) - 1.0)
    result = {f"fraction_within_{level:g}": float(np.mean(relative <= level)) for level in FRACTION_LEVELS}
    result["cells_beyond_2e-5"] = int(np.sum(relative > 2e-5))
    result["quantiles_50_90_99_99.9"] = [float(q) for q in np.quantile(relative, [0.5, 0.9, 0.99, 0.999])]
    result["max"] = float(relative.max())
    return result


def cpu_device():
    """The CPU device of this process, or ``None`` when JAX runs on another platform only."""
    try:
        return jax.devices("cpu")[0]
    except RuntimeError:
        return None


# -------------------------------------------------------------
# ======================== ↓ Wind ↓ ===========================
# -------------------------------------------------------------


def _wind_steps(name):
    """The operations of ``_cgols_wind_source`` in order: ``(quantity, function of the earlier quantities)``.

    The cluster and disk profiles are the library's own function; the operations after them, where the momentum
    source is formed, are written out as in the library."""
    import _cgols_wind_cases as cases
    import make_golden_cgols_wind as evaluation
    from astronomix._modules._cgols_wind._cgols_wind import _cluster_injection_profile

    config = evaluation.wind_config(name)
    dx = config.grid_spacing
    schedule = lambda rates: lambda q: jnp.interp(q["time"], q["schedule_times"], q[rates])  # noqa: E731
    steps = [("mdot", schedule("mass_rates")), ("edot", schedule("energy_rates"))]
    if name == "central":
        steps += [
            ("depth", lambda q: cases.INJECTION_RADIUS + dx / 2 - q["r"]),
            ("depth_over_dx", lambda q: q["depth"] / dx),
            ("weights", lambda q: jnp.clip(q["depth_over_dx"], 0.0, 1.0)),
            ("weight_sum", lambda q: jnp.sum(q["weights"])),
            ("volume", lambda q: q["weight_sum"] * dx**3),
            ("mass_rate", lambda q: q["mdot"] / q["volume"]),
            ("mass_rate_dt", lambda q: q["mass_rate"] * q["dt"]),
            ("density_source", lambda q: q["mass_rate_dt"] * q["weights"]),
        ]
    else:
        if name.startswith(("clusters", "local")):
            steps += [
                ("cos_azimuth", lambda q: jnp.cos(jnp.asarray(cases.CLUSTER_AZIMUTHS))),
                ("sin_azimuth", lambda q: jnp.sin(jnp.asarray(cases.CLUSTER_AZIMUTHS))),
            ]
        steps += [
            (
                "profile",
                lambda q: _cluster_injection_profile(
                    evaluation.wind_params(), q["time"], config, evaluation.helper_data()
                ),
            ),
            ("mdot_dt", lambda q: q["mdot"] * q["dt"]),
            ("density_source", lambda q: q["mdot_dt"] * q["profile"]),
        ]
    return steps + [
        ("density_ratio", lambda q: q["density_source"] / q["density"]),
        ("one_plus_ratio", lambda q: 1 + q["density_ratio"]),
        ("root", lambda q: jnp.sqrt(q["one_plus_ratio"])),
        ("root_minus_one", lambda q: q["root"] - 1.0),
        ("momentum_x_source", lambda q: q["momentum_x"] * q["root_minus_one"]),
        # the same three operations compiled together
        ("root_minus_one_fused", jax.jit(lambda q: jnp.sqrt(1 + q["density_source"] / q["density"]) - 1.0)),
    ]


def _wind_inputs(time):
    import _cgols_wind_cases as cases

    state = cases.conserved_state()
    return {
        key: jnp.asarray(value)
        for key, value in dict(
            time=time,
            dt=cases.DT,
            schedule_times=cases.SCHEDULE_TIMES,
            mass_rates=cases.SCHEDULE_MASS_RATES,
            energy_rates=cases.SCHEDULE_ENERGY_RATES,
            r=cases.padded_radius(),
            density=state[0],
            momentum_x=state[1],
        ).items()
    }


def wind_steps(name, time, cpu):
    """Every operation of the source on this backend against the CPU: the chain, and each operation alone."""
    steps = _wind_steps(name)

    def chain():
        quantities = _wind_inputs(time)
        for quantity, function in steps:
            quantities[quantity] = function(quantities)
        return {key: np.asarray(value) for key, value in quantities.items()}

    here = chain()
    with jax.default_device(cpu):
        reference = chain()
    result = {"first_difference_in_chain": None, "first_difference_alone": None, "steps": {}}
    for key in _wind_inputs(time):
        assert np.array_equal(here[key], reference[key]), key
    for quantity, function in steps:
        alone = np.asarray(function({key: jnp.asarray(value) for key, value in reference.items()}))
        entry = {"chain": compare(here[quantity], reference[quantity]), "alone": compare(alone, reference[quantity])}
        for kind in ("chain", "alone"):
            if result[f"first_difference_{'in_chain' if kind == 'chain' else kind}"] is None:
                if not entry[kind]["identical"]:
                    result[f"first_difference_{'in_chain' if kind == 'chain' else kind}"] = quantity
        result["steps"][quantity] = entry
    return result


def _source_entry(value, reference, state):
    """A source against its reference per variable. For the momenta also in units of the rounding of the cell's own
    momentum: the source is ``m (sqrt(1 + drho / rho) - 1)``, so the rounding of the square root (near 1) is an
    absolute error of ``eps |m|``, whatever the size of the source."""
    eps = float(np.finfo(np.float32).eps)
    entry = {"all": compare(value, reference)}
    for index, variable in enumerate(("density", "momentum_x", "momentum_y", "momentum_z", "energy")):
        entry[variable] = compare(value[index], reference[index])
        difference = np.abs(value[index].astype(np.float64) - reference[index].astype(np.float64))
        cell_state = np.abs(state[index].astype(np.float64))
        in_state_units = difference / (eps * cell_state)
        worst = np.unravel_index(int(np.argmax(in_state_units)), difference.shape)
        entry[variable]["max_difference_over_eps_times_cell_value"] = float(in_state_units[worst])
        entry[variable]["ulps_of_largest_source"] = float(
            difference.max() / (eps * max(float(np.max(np.abs(reference[index]))), 1e-300))
        )
        entry[variable]["worst_cell"] = {
            "index": [int(i) for i in worst],
            "value": float(value[index][worst]),
            "reference": float(reference[index][worst]),
            "cell_state": float(state[index][worst]),
            "density_source_over_density": float(reference[0][worst] / state[0][worst]),
        }
    # what the stage does with it: the state after adding the source
    updated, updated_reference = state + value, state + reference
    entry["state_plus_source"] = compare(updated, updated_reference)
    entry["nonzero_cells_agree"] = bool(np.array_equal(value != 0, reference != 0))
    return entry


def measure_wind():
    import _cgols_wind_cases as cases
    import make_golden_cgols_wind as evaluation
    import test_cgols_wind_golden as tests

    from astronomix._modules._explicit_sources import explicit_sources
    from astronomix._modules._source_time_step_limits import source_time_step_limit

    with np.load(tests.GOLDEN_PATH) as data:
        golden = {key: data[key] for key in data.files}
    cpu = cpu_device()
    state = np.asarray(cases.conserved_state(), np.float32)
    result = {"source": {}, "hook": {}, "limit": {}, "steps": {}, "full_step": {}, "tables_identical": None}
    for name in cases.CASES:
        for time in cases.TIMES:
            key = f"{name}@{time}"
            config = evaluation.wind_config(name)
            variables = evaluation.registered_variables(config)
            reference = golden[f"source/{key}"]
            result["source"][key] = _source_entry(evaluation.evaluate_source(name, time), reference, state)
            hook = explicit_sources(
                jnp.asarray(cases.conserved_state()),
                jnp.asarray(cases.DT),
                cases.GAMMA,
                config,
                tests._step_params(time),
                evaluation.helper_data(),
                variables,
            )
            result["hook"][key] = _source_entry(np.asarray(hook), reference, state)
            limit = source_time_step_limit(
                jnp.asarray(cases.primitive_state()),
                jnp.asarray(time),
                config,
                tests._step_params(time),
                evaluation.helper_data(),
                variables,
            )
            result["limit"][key] = compare(limit, golden[f"limit/{key}"])
            if cpu is not None and time > 0.0:
                result["steps"][key] = wind_steps(name, time, cpu)
                with jax.default_device(cpu):
                    here = compare(evaluation.evaluate_source(name, time), reference)
                result["steps"][key]["source_on_the_cpu_of_this_process_is_golden"] = here["identical"]
    tables = evaluation.placement_tables()
    result["tables_identical"] = all(np.array_equal(value, golden[key]) for key, value in tables.items())
    with jax.enable_x64(True):
        for name in cases.STEP_CASES:
            final, reference = evaluation.run_step(name), golden[f"step/{name}"]
            result["full_step"][name] = [compare(a, b) for a, b in zip(final, reference)]
    return result


# -------------------------------------------------------------
# ======================= ↓ Cooling ↓ =========================
# -------------------------------------------------------------


def upstream_cooling_module():
    """Upstream's ``_cooling.py`` of the golden file, from the git object of this checkout (``None`` without it)."""
    from make_golden_cooling import UPSTREAM_SOURCE

    shown = subprocess.run(["git", "-C", REPOSITORY, "show", UPSTREAM_SOURCE], capture_output=True, text=True)
    if shown.returncode:
        return None
    module = types.ModuleType("upstream_cooling")
    sys.modules["upstream_cooling"] = module
    exec(compile(shown.stdout, "upstream_cooling.py", "exec"), module.__dict__)
    return module


def _backward_euler_residual(name, state, pressure):
    """``|T - T_old - dt dT/dt(T)| / T_old`` of a result, evaluated in float64: how well it solves the equation of
    the implicit update (cells reverted to their old temperature at the floor have the size of the rate instead)."""
    import _cooling_cases as cases
    from astronomix._modules._cooling import _cooling as cooling

    with jax.enable_x64(True):
        config, params, _ = cases.upstream_case(name)
        density = jnp.asarray(state[0], jnp.float64)
        convert = lambda p: cooling.get_temperature_from_pressure(  # noqa: E731
            density, jnp.asarray(p, jnp.float64), params.hydrogen_mass_fraction, params.metal_mass_fraction
        )
        old, new = convert(state[4]), convert(pressure)
        rate = cooling.dtemperature_dt(
            density, new, params.hydrogen_mass_fraction, params.metal_mass_fraction, cases.GAMMA,
            config.cooling_curve_config, params.cooling_curve_params, heating_rate=params.heating_rate,
        )
        residual = np.asarray(jnp.abs(new - old - 0.05 * rate) / old)
        moved = np.asarray(new != old)
    residual = residual[moved]
    return {
        "cells_moved": int(moved.sum()),
        "quantiles_50_90_99_99.9": [float(q) for q in np.quantile(residual, [0.5, 0.9, 0.99, 0.999])],
        "max": float(residual.max()),
        "cells_above_1e-5": int(np.sum(residual > 1e-5)),
    }


def measure_cooling_upstream():
    import _cooling_cases as cases
    import test_cooling_port as tests
    from astronomix._modules._cooling import _cooling as cooling

    golden = tests.GOLDEN_UPSTREAM
    upstream = upstream_cooling_module()
    result = {"upstream_module_available": upstream is not None}
    original_state = cases.upstream_state
    for tag, dtype in tests.DTYPES.items():
        for name in cases.UPSTREAM_CASES:
            with tests._precision(tag):
                state, port = cases.evaluate_upstream_case(name, dtype, cooling.update_pressure_by_cooling)
                _, port_moved = cases.evaluate_upstream_case(
                    name, dtype, cooling.update_pressure_by_cooling, density_ulps=1
                )
                # the same update from the stored (CPU) state: the rounding of the input taken out
                cases.upstream_state = lambda dtype, seed=1, density_ulps=0: jnp.asarray(golden[f"state/{tag}"])
                try:
                    _, port_same_input = cases.evaluate_upstream_case(
                        name, dtype, cooling.update_pressure_by_cooling
                    )
                finally:
                    cases.upstream_state = original_state
                upstream_here = upstream_moved_here = None
                if upstream is not None:
                    _, upstream_here = cases.evaluate_upstream_case(name, dtype, upstream.update_pressure_by_cooling)
                    _, upstream_moved_here = cases.evaluate_upstream_case(
                        name, dtype, upstream.update_pressure_by_cooling, density_ulps=1
                    )
            stored = golden[f"{name}/{tag}/pressure"]
            stored_moved = golden[f"{name}/{tag}/pressure_density_one_ulp_up"]
            entry = {
                "state": compare(state, golden[f"state/{tag}"]),
                "port_vs_stored_upstream": distribution(port, stored),
                "port_from_stored_state_vs_stored_upstream": distribution(port_same_input, stored),
                "stored_upstream_moved_one_ulp_vs_stored_upstream": distribution(stored_moved, stored),
                "port_moved_one_ulp_vs_port": distribution(port_moved, port),
                "explicit_units_of_the_larger_pressure": float(
                    np.max(
                        np.abs(port - stored)
                        / (np.finfo(port.dtype).eps * np.maximum(np.abs(state[4]), np.abs(stored)))
                    )
                ),
            }
            if upstream is not None:
                entry["upstream_here_vs_stored_upstream"] = distribution(upstream_here, stored)
                entry["upstream_moved_one_ulp_vs_upstream_here"] = distribution(upstream_moved_here, upstream_here)
                entry["port_vs_upstream_here"] = distribution(port, upstream_here)
            if "implicit" in name:
                entry["residual_port"] = _backward_euler_residual(name, state, port)
                entry["residual_stored_upstream"] = _backward_euler_residual(name, golden[f"state/{tag}"], stored)
                if upstream is not None:
                    entry["residual_upstream_here"] = _backward_euler_residual(name, state, upstream_here)
            if name.startswith("piecewise_implicit") and tag == "f32":
                # the raw results, to look at single cells afterwards
                entry["pressures"] = {"state": state[4].tolist(), "port": port.tolist()}
                if upstream is not None:
                    entry["pressures"]["upstream_here"] = upstream_here.tolist()
            # the rate itself at the initial state, against the CPU of this process
            cpu = cpu_device()
            if cpu is not None:
                config, params, _ = cases.upstream_case(name)
                stored_state = golden[f"state/{tag}"]

                def rate_terms():
                    curve = params.cooling_curve_params
                    density, pressure = jnp.asarray(stored_state[0]), jnp.asarray(stored_state[4])
                    temperature = cooling.get_temperature_from_pressure(density, pressure, 0.7, 0.02)
                    terms = {"temperature": temperature}
                    if hasattr(curve, "log10_T_table"):
                        terms["table_10**log10_T"] = 10 ** jnp.asarray(curve.log10_T_table, dtype)
                        terms["table_10**log10_Lambda"] = 10 ** jnp.asarray(curve.log10_Lambda_table, dtype)
                    terms["cooling_rate"] = cooling._cooling_rate(
                        temperature, density, config.cooling_curve_config, curve
                    )
                    terms["dtemperature_dt"] = cooling.dtemperature_dt(
                        density, temperature, 0.7, 0.02, cases.GAMMA, config.cooling_curve_config, curve,
                        heating_rate=params.heating_rate,
                    )
                    return {key: np.asarray(value) for key, value in terms.items()}

                with tests._precision(tag):
                    here = rate_terms()
                    with jax.default_device(cpu):
                        reference = rate_terms()
                entry["rate_terms_vs_cpu"] = {key: compare(here[key], reference[key]) for key in here}
            result[f"{name}/{tag}"] = entry
    return result


def measure_cooling_main():
    import _cooling_cases as cases
    import test_cooling_port as tests
    from astronomix._modules._cooling import _cooling as cooling

    result = {}
    for name, tag in tests._MODEL_B_PARAMETERS:
        with tests._precision(tag):
            state, pressure = cases.evaluate_model_b_case(name, tests.DTYPES[tag], cooling.update_pressure_by_cooling)
        reference = tests.GOLDEN_MAIN[f"{name}/{tag}/pressure"]
        result[f"{name}/{tag}"] = {
            "state": compare(state, tests.GOLDEN_MAIN[f"{name}/{tag}/state"]),
            "pressure": compare(pressure, reference),
            "distribution": distribution(pressure, reference),
        }
    for name, clamp, tag in tests._LIMIT_PARAMETERS:
        with tests._precision(tag):
            limit = cases.evaluate_limit_case(name, clamp, tests.DTYPES[tag], cooling.cooling_time_step_limit)
        key = f"limit/{name}/clamp{int(clamp)}/{tag}"
        result[key] = compare(limit, tests.GOLDEN_MAIN[key])
    return result


def measure_cooling_kernel():
    """The kernel (interpreted, as in the test, and compiled on a GPU) against the native loop."""
    import _cooling_cases as cases
    import test_cooling_port as tests
    from astronomix import NATIVE_JAX, PALLAS, BackendConfig, SimulationParams
    from astronomix._modules._cooling import _cooling as cooling
    from astronomix._modules._cooling import _cooling_pallas as kernel_module
    from make_golden_cooling import PALLAS_BLOCK_SHAPE

    result = {}
    with jax.enable_x64(False):
        config, make_params = cases.model_b_case("b_fuv_los")
        centres = cases.cell_centers(jnp.float32)
        cooling_params = make_params(centres)
        params = SimulationParams(gamma=cases.GAMMA, cooling_params=cooling_params)
        state = cases.model_b_state(cooling_params, jnp.float32)

        def pressure(state, cooling_config, backend_config):
            return cooling.update_pressure_by_cooling(
                state, cases.REGISTRY, cooling_config, params, cases.TIME_STEP, grid_spacing=cases.GRID_SPACING,
                helper_data=centres, time=cases.TIME, backend_config=backend_config,
            )[cases.REGISTRY.pressure_index]

        calls = []
        original = kernel_module._update_temperature_subcycled_pallas_local
        original_pallas_call = kernel_module.pl.pallas_call

        def counting_local(*arguments, **options):
            calls.append("kernel build")
            return original(*arguments, **options)

        def counting_pallas_call(*arguments, **options):
            calls.append(f"pallas_call(interpret={options.get('interpret')})")
            return original_pallas_call(*arguments, **options)

        backends = {"native": (config, BackendConfig(backend=NATIVE_JAX))}
        pallas_config = config._replace(pallas_subcycling=True)
        for label, interpret in (("interpreted", True), ("compiled", False)):
            if interpret or jax.default_backend() == "gpu":
                backends[label] = (
                    pallas_config,
                    BackendConfig(backend=PALLAS, pallas_interpret=interpret, pallas_block_shape=PALLAS_BLOCK_SHAPE),
                )
        kernel_module._update_temperature_subcycled_pallas_local = counting_local
        kernel_module.pl.pallas_call = counting_pallas_call
        values = {}
        try:
            for label, (cooling_config, backend_config) in backends.items():
                calls.clear()
                jaxpr = str(jax.make_jaxpr(lambda s: pressure(s, cooling_config, backend_config))(state))
                values[label] = np.asarray(pressure(state, cooling_config, backend_config))
                result[label] = {
                    "calls": sorted(set(calls)),
                    "num_calls": len(calls),
                    "jaxpr_has_pallas_call": "pallas_call" in jaxpr,
                    "jaxpr_has_update_temperature_subcycled": "update_temperature_subcycled" in jaxpr,
                }
        finally:
            kernel_module._update_temperature_subcycled_pallas_local = original
            kernel_module.pl.pallas_call = original_pallas_call
        for label, value in values.items():
            result[label]["vs_native"] = compare(value, values["native"])
            result[label]["vs_native_distribution"] = distribution(value, values["native"])
            result[label]["vs_golden_kernel"] = compare(value, tests.GOLDEN_MAIN["operator/pallas"])
    return result


# -------------------------------------------------------------
# ================== ↓ Emission and radius ↓ ==================
# -------------------------------------------------------------


def measure_emission():
    import test_emission_golden as tests
    from astronomix.analysis_helpers import emission

    with np.load(tests.GOLDEN_PATH) as data:
        golden = {key: data[key] for key in data.files if not key.startswith("meta/")}
    port = tests.emission_results(emission)
    differing, failing = {}, []
    for key in sorted(golden):
        entry = compare(port[key], golden[key])
        if not entry.get("identical", False):
            differing[key] = entry
        problem = tests._difference(key, golden[key], np.asarray(port[key]))
        if problem is not None:
            failing.append(f"{key}: {problem}")
    eager_jit = {
        key: compare(port[key.replace("/eager/", "/jit/")], port[key]) for key in sorted(port) if "/eager/" in key
    }
    groups = {}
    for key, entry in differing.items():
        # e.g. float32/maps, float32/luminosity, float32/0.3-1 (a band's kernels)
        group = groups.setdefault("/".join(key.split("/")[:2]), {"arrays": 0})
        group["arrays"] += 1
        for measure in ("difference_over_max", "max_relative_where_large"):
            if entry.get(measure) is not None:
                group[measure] = max(group.get(measure, 0.0), entry[measure])
    return {
        "num_arrays": len(golden),
        "num_differing": len(differing),
        "failing_the_test": failing,
        "largest_by_group": groups,
        "differing": differing,
        "jit_vs_eager_maps": eager_jit,
    }


def measure_radius():
    """The three ways ``helper_data.r`` is built, and the winds' masks and weights on each."""
    import test_helper_data as tests
    from astronomix.data_classes.simulation_helper_data import HelperDataRequirements, get_helper_data

    r_only = HelperDataRequirements(needs_r=True)
    sharding = tests._state_sharding((1, 1, 1, 1), tests.PartitionSpec(*tests.AXES))
    dx = 1.0 / 16
    result = {}
    for x64 in (False, True):
        for padded in (False, True):
            with jax.enable_x64(x64):
                config = tests.GRID_CONFIG
                everything = get_helper_data(config, padded=padded)
                radii = {
                    "axes": get_helper_data(config, padded=padded, requirements=r_only).r,
                    "meshgrid": everything.r,
                    "jitted_axes": get_helper_data(config, sharding, padded=padded, requirements=r_only).r,
                    "jitted_meshgrid": get_helper_data(config, sharding, padded=padded).r,
                }
                cpu = cpu_device()
                if cpu is not None:
                    with jax.default_device(cpu):
                        radii["axes_on_the_cpu"] = get_helper_data(config, padded=padded, requirements=r_only).r
                        axis_cpu = np.asarray(get_helper_data(config, padded=padded).cell_centers_z)
                reference = np.asarray(radii["axes"])
                entry = {}
                if cpu is not None:
                    entry["axis_z_vs_cpu"] = compare(everything.cell_centers_z, axis_cpu)
                # radii that hit cell centres (the hard comparisons r <= R) and ones that do not
                edges = np.unique(reference)
                for label, radius in radii.items():
                    r = np.asarray(radius)
                    users = {"r": compare(r, reference)}
                    # a hard mask at every radius that occurs: how many cells change side, at worst
                    flips = [int(np.sum((r <= edge) != (reference <= edge))) for edge in edges[:: max(1, len(edges) // 200)]]
                    users["hard_mask_cells_flipped_at_a_radius_of_the_grid"] = max(flips)
                    for injection in (0.3, 3 * dx, 5 * dx):
                        def cgols(field):
                            return jnp.clip((injection + dx / 2 - field) / dx, 0.0, 1.0)

                        def stellar(field, taper=1.3 * injection):
                            return jnp.where(
                                field <= injection, 1.0,
                                jnp.where((field > injection) & (field <= taper),
                                          (taper - field) / (taper - injection), 0.0),
                            )

                        for user, function in (("cgols_weights", cgols), ("stellar_wind_mask", stellar)):
                            mine, theirs = np.asarray(function(radius)), np.asarray(function(radii["axes"]))
                            users[f"{user}(R={injection:g})"] = {
                                "max_abs_difference": float(np.max(np.abs(mine - theirs))),
                                "relative_difference_of_the_sum": float(abs(mine.sum(dtype=np.float64)
                                    / theirs.sum(dtype=np.float64) - 1.0)),
                                "support_changes_in_cells": int(np.sum((mine > 0) != (theirs > 0))),
                            }
                    entry[label] = users
            result[f"{'float64' if x64 else 'float32'}/{'padded' if padded else 'unpadded'}"] = entry
    return result


# -------------------------------------------------------------
# ====================== ↓ Chemistry ↓ ========================
# -------------------------------------------------------------


def by_row(value, reference):
    """The difference per row (variable or species) of a state-shaped array: in ulps, relative to the value of the cell
    and to the largest value of the row, with the cell of the most ulps."""
    value, reference = np.asarray(value), np.asarray(reference)
    assert value.shape == reference.shape and value.dtype == reference.dtype, (value.dtype, reference.dtype)
    rows = []
    for index in range(value.shape[0]):
        a, b = value[index].astype(np.float64), reference[index].astype(np.float64)
        difference = np.abs(a - b)
        ulps = difference / np.spacing(np.maximum(np.abs(value[index]), np.abs(reference[index])))
        worst = np.unravel_index(int(np.argmax(ulps)), ulps.shape)
        largest = float(np.max(np.abs(b)))
        rows.append(
            {
                "max_ulps": float(ulps.max()),
                "over_largest_of_row": float(difference.max() / largest) if largest else float(difference.max()),
                "largest_of_row": largest,
                "at_most_ulps": {
                    "cell": [int(i) for i in worst],
                    "value": float(a[worst]),
                    "reference": float(b[worst]),
                    "difference_over_largest_of_row": float(difference[worst] / largest) if largest else None,
                },
            }
        )
    return rows


def rows_summary(rows):
    """The largest ulp count and the largest difference over the largest value of its row."""
    return {
        "max_ulps": max(row["max_ulps"] for row in rows),
        "over_largest_of_row": max(row["over_largest_of_row"] for row in rows),
    }


def _one_ulp_noise(array, seed=5):
    """The array with every element moved by -1, 0 or 1 ulp (zeros stay)."""
    array = np.asarray(array)
    direction = np.where(array == 0.0, 0, np.random.default_rng(seed).integers(-1, 2, array.shape))
    moved = np.nextafter(array, np.where(direction > 0, np.inf, -np.inf))
    return jnp.asarray(np.where(direction == 0, array, moved))


NOISE_SEEDS = (5, 6, 7, 8)


def _worst_response(respond, reference, differences, measure="max_ulps"):
    """The largest difference to ``reference`` over runs from inputs moved by one ulp with different seeds:
    ``respond(seed)`` gives a run, ``differences(run, reference)`` its comparison."""
    runs = [differences(respond(seed), reference) for seed in NOISE_SEEDS]
    return {**max(runs, key=lambda run: run[measure]), "every_seed": [run[measure] for run in runs]}


def _float_leaves(tree):
    """The dtype of every array leaf of a pytree by its path, floats only."""
    leaves = jax.tree_util.tree_flatten_with_path(tree)[0]
    return {
        jax.tree_util.keystr(path): str(leaf.dtype)
        for path, leaf in leaves
        if hasattr(leaf, "dtype") and jnp.issubdtype(leaf.dtype, jnp.floating)
    }


def _single_precision(function, *arguments):
    """Where a function works in float32: the operations of its jaxpr with a float32 result, and the number of
    float32 instructions in the program compiled for this backend."""
    found = {}

    def walk(jaxpr):
        for equation in jaxpr.eqns:
            for variable in equation.outvars:
                if str(getattr(variable.aval, "dtype", "")) == "float32":
                    found[equation.primitive.name] = found.get(equation.primitive.name, 0) + 1
            for inner in jax_core.jaxprs_in_params(equation.params):
                walk(inner)

    walk(jax.make_jaxpr(function)(*arguments).jaxpr)
    text = jax.jit(function).lower(*arguments).compile().as_text()
    return {"jaxpr_float32_results": found, "compiled_float32": text.count("f32["), "compiled_float64": text.count("f64[")}


def _transport_steps(name):
    """The operations of ``advect_chemical_species`` in order (the first right-hand side of the Runge-Kutta scheme
    spelled out along x), then the library's own functions."""
    import _chemistry_cases as cases
    from astronomix._fluid_equations import _passive_scalars as advection
    from astronomix._modules._chemistry import _species_transport as transport

    config, params, registered_variables, state, helper_data = cases.transport_case(name)
    chemistry_config = config.chemistry_config
    start = registered_variables.chemistry_species_index
    reduced = registered_variables._replace(
        num_vars=start, chemistry_species_index=-1, num_chemical_species=0, chemistry_species_active=False
    )
    density_index, velocity_index = registered_variables.density_index, registered_variables.velocity_index
    dx, dt = config.grid_spacing, cases.TRANSPORT_DT
    epsilon, omega_weights = advection.WENO_EPSILON, advection._weno_omega_weights_ad
    shift = advection._shift

    def velocities(q):
        return [q["state"][index] for index in (velocity_index.x, velocity_index.y, velocity_index.z)]

    def totals(q):
        element_totals, charge_total = transport.conserved_totals(q["abundances"], chemistry_config)
        if element_totals is None:
            return q["abundances"][:0]
        return jnp.concatenate([element_totals, charge_total[None]])

    def stencil(q, offset):
        return shift(q["ratios"], -offset, axis=1)

    def smoothness(q, which):
        a, b, c = [stencil(q, offset) for offset in {0: (-2, -1, 0), 1: (-1, 0, 1), 2: (0, 1, 2)}[which]]
        slope = {0: a - 4.0 * b + 3.0 * c, 1: a - c, 2: 3.0 * a - 4.0 * b + c}[which]
        return 13.0 / 12.0 * (a - 2.0 * b + c) ** 2 + 0.25 * slope**2

    def weights(q):
        return jnp.stack(
            omega_weights(
                q["smoothness_0"], q["smoothness_1"], q["smoothness_2"], epsilon, advection._WENO_ALPHA_SUM_FLOOR
            )
        )

    steps = [
        ("abundances", lambda q: q["state"][start:] / q["state"][density_index][None]),
        ("totals", totals),
        ("scalars", lambda q: jnp.concatenate([q["abundances"], q["totals"]])),
        (
            "conserved_stack",
            lambda q: jnp.concatenate(
                [q["state"][density_index][None], q["scalars"] * q["state"][density_index][None]]
            ),
        ),
        ("substeps", lambda q: advection._substep_count(velocities(q), dx, dt, config).astype(jnp.float64)),
        ("ratios", lambda q: q["conserved_stack"][1:] / q["conserved_stack"][0][None]),
        *((f"smoothness_{i}", lambda q, i=i: smoothness(q, i)) for i in range(3)),
        ("weights", weights),
        ("weight_1", lambda q: 1.0 - q["weights"][0] - q["weights"][1]),
        ("candidate_0", lambda q: (2.0 * stencil(q, -2) - 7.0 * stencil(q, -1) + 11.0 * stencil(q, 0)) / 6.0),
        ("candidate_1", lambda q: (-stencil(q, -1) + 5.0 * stencil(q, 0) + 2.0 * stencil(q, 1)) / 6.0),
        ("candidate_2", lambda q: (2.0 * stencil(q, 0) + 5.0 * stencil(q, 1) - stencil(q, 2)) / 6.0),
        (
            "face_value",
            lambda q: q["weights"][0] * q["candidate_0"]
            + q["weight_1"] * q["candidate_1"]
            + q["weights"][1] * q["candidate_2"],
        ),
        ("rhs", lambda q: advection._advection_rhs(q["conserved_stack"], velocities(q), dx, epsilon, omega_weights)),
        ("stage_1", lambda q: q["conserved_stack"] + dt * q["rhs"]),
        ("ratios_1", lambda q: q["stage_1"][1:] / q["stage_1"][0][None]),
        (
            "advected_and_restored",  # the library: the whole advection, compiled, and the restoration of the totals
            lambda q: transport.advect_chemical_species(
                q["state"][start:], q["state"][:start], jnp.asarray(dt), config, reduced,
                reference_abundances=params.chemistry_params.source_abundances,
            ),
        ),
    ]
    return steps, state, (config, params, helper_data)


def _with_input_state(module, case_function, state, function):
    """``function()`` while the case builder ``module.<case_function>`` returns ``state`` in place of its own."""
    original = getattr(module, case_function)

    def replaced(*arguments):
        problem = list(original(*arguments))
        problem[3] = jnp.asarray(state)
        return tuple(problem)

    setattr(module, case_function, replaced)
    try:
        return function()
    finally:
        setattr(module, case_function, original)


def _measure_transport(name, golden, cpu):
    import _chemistry_cases as cases

    def pieces():
        abundances, source_density, reattached = cases.transport_pieces(name)
        result = {"abundances": np.asarray(abundances), "reattached": np.asarray(reattached)}
        if source_density is not None:
            result["source_density"] = np.asarray(source_density)[None]
        return result

    steps, state, inputs = _transport_steps(name)
    entry = {"golden": {}, "input_dtypes": sorted(set(_float_leaves((state, inputs[1], inputs[2])).values()))}
    entry["input_float32"] = [k for k, v in _float_leaves((state, inputs[1], inputs[2])).items() if v == "float32"]
    here = pieces()
    for piece, value in here.items():
        reference = golden[f"transport/{name}/{piece}"]
        rows = by_row(value, reference[None] if piece == "source_density" else reference)
        entry["golden"][piece] = {**rows_summary(rows), "rows": rows}

    def differences(value, reference):
        rows = by_row(value, reference)
        return {**rows_summary(rows), "rows": rows}

    # the conditioning: the response of the same code on this backend and on the CPU to an input moved by one ulp
    def moved(function):
        return lambda seed: _with_input_state(cases, "transport_case", _one_ulp_noise(state, seed), function)

    transported = lambda: pieces()["abundances"]  # noqa: E731
    stepped = lambda: np.asarray(cases.evolve_one_step(name))  # noqa: E731
    entry["response_to_one_ulp_here"] = _worst_response(moved(transported), here["abundances"], differences)
    if cpu is not None:
        with jax.default_device(cpu):
            on_cpu = pieces()
            entry["response_to_one_ulp_on_the_cpu"] = _worst_response(
                moved(transported), on_cpu["abundances"], differences
            )
        entry["cpu_of_this_process_against_golden"] = rows_summary(
            by_row(on_cpu["abundances"], golden[f"transport/{name}/abundances"])
        )

        def chain():
            quantities = {"state": jnp.asarray(np.asarray(state))}
            for quantity, function in steps:
                quantities[quantity] = function(quantities)
            return {key: np.asarray(value) for key, value in quantities.items()}

        values = chain()
        with jax.default_device(cpu):
            reference = chain()
        first = {"chain": None, "alone": None}
        entry["steps"] = {}
        for quantity, function in steps:
            alone = np.asarray(function({key: jnp.asarray(value) for key, value in reference.items()}))
            step = {"dtype": str(values[quantity].dtype)}
            for kind, value in (("chain", values[quantity]), ("alone", alone)):
                if reference[quantity].size == 0:
                    step[kind] = None
                    continue
                shaped = [np.atleast_1d(array) for array in (value, reference[quantity])]
                rows = by_row(*[array[None] if array.ndim < 4 else array for array in shaped])
                step[kind] = {**rows_summary(rows), "worst": max(rows, key=lambda row: row["max_ulps"])["at_most_ulps"]}
                if first[kind] is None and step[kind]["max_ulps"] > 100:
                    first[kind] = quantity
            entry["steps"][quantity] = step
        entry["first_above_100_ulp"] = first

    def compiled(state):
        return _with_traced_state(cases, "transport_case", state, lambda: cases.transport_pieces(name)[2])

    entry["single_precision"] = _single_precision(compiled, state)
    entry["one_step"] = differences(stepped(), golden[f"evolve/{name}"])
    if cpu is not None:
        with jax.default_device(cpu):
            entry["one_step_response_to_one_ulp_on_the_cpu"] = _worst_response(moved(stepped), stepped(), differences)
    return entry


def _with_traced_state(module, case_function, state, function):
    """As ``_with_input_state`` with a tracer: the case is built outside the trace, its state is replaced."""
    original = getattr(module, case_function)

    def replaced(*arguments):
        with jax.ensure_compile_time_eval():
            problem = list(original(*arguments))
        problem[3] = state
        return tuple(problem)

    setattr(module, case_function, replaced)
    try:
        return function()
    finally:
        setattr(module, case_function, original)


def _measure_reaction(name, golden, cpu, scratch):
    import _chemistry_cases as cases

    problem = cases.reaction_case(scratch, name)
    config, params, registered_variables, state = problem[:4]
    chemistry_params = params.chemistry_params
    rtol, atol = float(chemistry_params.rtol), float(chemistry_params.atol)
    start, pressure = registered_variables.chemistry_species_index, registered_variables.pressure_index
    golden_output = golden[f"reaction/{name}/output"]

    def solver_state(output):
        """What the solver integrates, per cell: the species and the temperature (code units = CGS and Kelvin)."""
        output = np.asarray(output)
        species = output[start:]
        return np.concatenate([species, (output[pressure] / species.sum(axis=0))[None]])

    def differences(value, reference):
        """Ulps and the difference in units of the solver's error test, ``atol + rtol |y|`` per component (the root
        mean square over the components of a cell is what a step may be wrong by)."""
        rows = by_row(value, reference)
        a, b = solver_state(value), solver_state(reference)
        scaled = np.abs(a - b) / (atol + rtol * np.maximum(np.abs(a), np.abs(b)))
        worst = np.unravel_index(int(np.argmax(scaled)), scaled.shape)
        return {
            **rows_summary(rows),
            "rows": rows,
            "in_units_of_the_tolerance": float(scaled.max()),
            "rms_of_a_cell_in_units_of_the_tolerance": float(np.sqrt(np.mean(scaled**2, axis=0)).max()),
            "per_component": [float(v) for v in scaled.reshape(scaled.shape[0], -1).max(axis=1)],
            "worst": {"component": int(worst[0]), "cell": [int(i) for i in worst[1:]],
                      "value": float(a[worst]), "reference": float(b[worst])},
        }

    def react(state=None, chemistry=None):
        """The per-step update of the case, from another state or with other chemistry parameters."""
        original = cases.reaction_case

        def replaced(*arguments):
            changed = list(problem_here)
            if state is not None:
                changed[3] = jnp.asarray(state)
            if chemistry is not None:
                changed[1] = changed[1]._replace(chemistry_params=changed[1].chemistry_params._replace(**chemistry))
            return tuple(changed)

        problem_here = original(scratch, name)
        cases.reaction_case = replaced
        try:
            return np.asarray(cases.per_step_reaction(scratch, name))
        finally:
            cases.reaction_case = original

    here = react()
    entry = {
        "rtol": rtol,
        "atol": atol,
        "input_identical": bool(np.array_equal(np.asarray(state), golden[f"reaction/{name}/input"])),
        "input_float32": [k for k, v in _float_leaves((state, params, problem[4])).items() if v == "float32"],
        "golden": differences(here, golden_output),
        "again_here_identical": bool(np.array_equal(react(), here)),
        "response_to_one_ulp_here": _worst_response(
            lambda seed: react(state=_one_ulp_noise(state, seed)), here, differences, "in_units_of_the_tolerance"
        ),
    }
    if name.startswith("kvaerno5"):
        # the solver's own error at the tolerance of the case, and what is left of the difference to the CPU at a
        # hundred times tighter one: a difference of the equations stays, one of the step sizes goes
        tight = dict(rtol=rtol * 1e-2, atol=atol * 1e-2)
        tight_here = react(chemistry=tight)
        entry["golden_against_tight_here"] = differences(golden_output, tight_here)
    if cpu is not None:
        try:
            with jax.default_device(cpu):
                on_cpu = react()
                entry["response_to_one_ulp_on_the_cpu"] = _worst_response(
                    lambda seed: react(state=_one_ulp_noise(state, seed)), on_cpu, differences,
                    "in_units_of_the_tolerance",
                )
                tight_cpu = react(chemistry=tight) if name.startswith("kvaerno5") else None
            entry["cpu_of_this_process_against_golden"] = differences(on_cpu, golden_output)
            if tight_cpu is not None:
                entry["tight_here_against_tight_on_the_cpu"] = differences(tight_here, tight_cpu)
        except Exception:  # the Warp kernel is compiled for the devices of the default backend only
            entry["on_the_cpu_error"] = traceback.format_exc()[-1500:]

    # the right-hand side itself at the input state, against the CPU
    from astronomix._modules._chemistry._chemistry import chemistry_temperature_kelvin

    network = chemistry_params.network

    def right_hand_side():
        fields = jnp.asarray(np.asarray(state))
        temperature = chemistry_temperature_kelvin(
            fields, registered_variables, config.chemistry_config, chemistry_params
        )
        cells = fields[start:].reshape(fields.shape[0] - start, -1).T
        kelvin = temperature.reshape(-1)
        species_rate = jax.vmap(
            lambda n, t: network(
                0.0, n, t, chemistry_params.cosmic_ray_rate, chemistry_params.fuv_field,
                chemistry_params.visual_extinction, chemistry_params.rate_modifier_a, chemistry_params.rate_modifier_b,
            )
        )(cells, kelvin)
        temperature_rate = jax.vmap(
            lambda n, t: network.temperature_derivative(
                n, t, cases.GAMMA, chemistry_params.cosmic_ray_rate, chemistry_params.fuv_field
            )
        )(cells, kelvin)
        return np.concatenate([np.asarray(species_rate).T, np.asarray(temperature_rate)[None], np.asarray(kelvin)[None]])

    if cpu is not None and name == "kvaerno5":
        value = right_hand_side()
        with jax.default_device(cpu):
            reference = right_hand_side()
        rows = by_row(value, reference)
        entry["right_hand_side"] = {**rows_summary(rows), "rows": rows, "dtype": str(value.dtype)}
    if name in ("kvaerno5", "emulator"):
        from astronomix._modules._chemistry._chemistry import update_chemistry

        entry["single_precision"] = _single_precision(
            lambda s: update_chemistry(
                s, registered_variables, config.chemistry_config, params, jnp.asarray(cases.REACTION_DT)
            ),
            state,
        )
    return entry


def _measure_clock(golden, cpu):
    import _chemistry_cases as cases
    from astronomix import time_integration
    from astronomix._modules._chemistry import _reaction_step

    original = _reaction_step.update_chemistry

    def run(seed=None):
        _reaction_step.update_chemistry = original
        calls = cases.record_reactions()
        try:
            state, config, params, registered_variables = cases.clock_problem()
            if seed is not None:
                state = _one_ulp_noise(state, seed)
            final = np.asarray(time_integration(state, config, params, registered_variables))
            jax.effects_barrier()
            return final, np.asarray(calls)
        finally:
            _reaction_step.update_chemistry = original
            jax.clear_caches()

    def differences(result, reference):
        rows = by_row(result[0], reference[0])
        entry = {**rows_summary(rows), "rows": rows, "num_reactions": [len(result[1]), len(reference[1])]}
        if len(result[1]) == len(reference[1]):
            entry["reaction_steps"] = compare(result[1], reference[1])
        return entry

    stored = (golden["clock/final"], golden["clock/reaction_steps"])
    here = run()
    entry = {"golden": differences(here, stored), "response_to_one_ulp_here": _worst_response(run, here, differences)}
    if cpu is not None:
        with jax.default_device(cpu):
            on_cpu = run()
            entry["cpu_of_this_process_against_golden"] = differences(on_cpu, stored)
            entry["response_to_one_ulp_on_the_cpu"] = _worst_response(run, on_cpu, differences)
    return entry


def measure_chemistry():
    import importlib.util
    import tempfile

    missing = [module for module in ("diffrax", "gradsolve", "warp") if importlib.util.find_spec(module) is None]
    if missing:
        return {"skipped": f"this interpreter has no {', '.join(missing)}"}
    import _chemistry_cases as cases

    with np.load(os.path.join(TESTS, "golden", "chemistry_main.npz")) as data:
        golden = {key: data[key] for key in data.files}
    cpu = cpu_device()
    result = {"transport": {}, "reaction": {}}

    def attempt(group, name, function, *arguments):
        start = clock.time()
        try:
            group[name] = function(*arguments)
        except Exception:
            group[name] = {"error": traceback.format_exc()}
            print(group[name]["error"], flush=True)
        print(f"  chemistry {name}: {clock.time() - start:.0f} s", flush=True)

    with jax.enable_x64(True), tempfile.TemporaryDirectory() as scratch:
        for name in cases.TRANSPORT_CASES:
            attempt(result["transport"], name, _measure_transport, name, golden, cpu)
        for name in cases.REACTION_CASES:
            attempt(result["reaction"], name, _measure_reaction, name, golden, cpu, scratch)
        attempt(result, "clock", _measure_clock, golden, cpu)
    return result


def measure_chemistry_boundary():
    import importlib.util

    if importlib.util.find_spec("diffrax") is None:
        return {"skipped": "this interpreter has no diffrax"}
    import _chemistry_cases as cases

    def differences(value, reference):
        rows = by_row(value, reference)
        return {**rows_summary(rows), "max_abs": float(np.max(np.abs(value - reference))), "rows": rows}

    result = {}
    with np.load(os.path.join(TESTS, "golden", "chemistry_main.npz")) as golden, jax.enable_x64(True):
        for name in cases.BOUNDARY_CASES:
            required, more, four = [
                np.asarray(cases.boundary_run(name, layers)) for layers in (None, 16, cases.MAIN_GHOST_LAYERS)
            ]
            stored = golden[f"boundary/{name}"]
            start = stored.shape[0] - len(cases.HYDROGEN_HELIUM)
            per_mass = [array[start:] / array[0][None] for array in (required, stored)]
            result[name] = {
                "four_layers_against_golden": differences(four, stored),
                "gas_against_golden": differences(required[:start], stored[:start]),
                "species_per_mass_against_golden": differences(*per_mass),
                "four_more_layers": differences(required, more),
            }
    return result


def _per_variable(value, reference):
    """The largest difference of a variable relative to its largest magnitude, and the comparison of the arrays."""
    scale = np.max(np.abs(reference), axis=tuple(range(1, reference.ndim)))
    difference = np.max(np.abs(value.astype(np.float64) - reference), axis=tuple(range(1, reference.ndim)))
    return {
        "all": compare(value, reference),
        "variables_over_max": [float(d / s) if s else float(d) for d, s in zip(difference, scale)],
    }


def measure_not_run_on_one_gpu():
    import test_cooling_port as cooling_tests
    import test_diagnostics_monitor as monitor_tests
    import test_helper_data as helper_tests
    import test_step_params as step_tests
    from astronomix._modules._cooling import _cooling as cooling
    from astronomix.time_stepping import _diagnostics_monitor
    from make_golden_cooling import operator_check_results

    result = {}
    # test_helper_data.py::test_stellar_wind_run_unchanged, the cases on one device
    with np.load(helper_tests.GOLDEN_PATH) as golden, jax.enable_x64(True):
        for name, (_, layout) in helper_tests.WIND_CASES.items():
            if layout is None:
                result[f"stellar_wind/{name}"] = _per_variable(helper_tests.run_case(name), golden[name])
    # test_step_params.py::test_padding_once_gives_the_same_run, on one device
    module, original = step_tests.time_integration_module, step_tests.time_integration_module.prepare_step_params
    for solver in ("fd", "vl2"):
        jax.clear_caches()
        (prepared,) = step_tests._final_states(solver, [None])
        jax.clear_caches()
        module.prepare_step_params = lambda params, *arguments: params
        try:
            (per_stage,) = step_tests._final_states(solver, [None])
        finally:
            module.prepare_step_params = original
            jax.clear_caches()
        result[f"padding_once_vs_per_stage/{solver}"] = _per_variable(prepared, per_stage)
    # test_diagnostics_monitor.py::test_monitor_on_one_and_four_devices, on one device
    class Patch:
        def setattr(self, target, name, value):
            setattr(target, name, value)

    original = _diagnostics_monitor._show_diagnostics
    try:
        for setup in monitor_tests.SETUPS:
            off, _ = monitor_tests._run(setup, False, None, Patch())
            on, _ = monitor_tests._run(setup, True, None, Patch())
            result[f"monitor_on_vs_off/{setup}"] = _per_variable(on, off)
    finally:
        _diagnostics_monitor._show_diagnostics = original
    # test_cooling_port.py::test_operator_check_reference_subcycles (slow)
    with jax.enable_x64(False):
        converged = operator_check_results(cooling.update_pressure_by_cooling)["operator/converged"]
    reference = cooling_tests.GOLDEN_MAIN["operator/converged"]
    result["cooling_converged_reference"] = {
        "pressure": compare(converged, reference), "distribution": distribution(converged, reference)
    }
    return result


SECTIONS = {
    "wind": measure_wind,
    "cooling_upstream": measure_cooling_upstream,
    "cooling_main": measure_cooling_main,
    "cooling_kernel": measure_cooling_kernel,
    "emission": measure_emission,
    "radius": measure_radius,
    "not_run_on_one_gpu": measure_not_run_on_one_gpu,
    "chemistry": measure_chemistry,
    "chemistry_boundary": measure_chemistry_boundary,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="the JSON file to write")
    parser.add_argument("--only", nargs="+", choices=sorted(SECTIONS), default=list(SECTIONS), help="sections to run")
    arguments = parser.parse_args()

    import astronomix

    commit = subprocess.run(["git", "-C", REPOSITORY, "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    device = jax.devices()[0]
    results = {
        "meta": {
            "commit": commit.strip(),
            "library": os.path.dirname(os.path.abspath(astronomix.__file__)),
            "jax": jax.__version__,
            "backend": jax.default_backend(),
            "device": device.device_kind,
            "num_devices": len(jax.devices()),
            "cpu_device_in_process": cpu_device() is not None,
            "XLA_FLAGS": os.environ.get("XLA_FLAGS", ""),
        }
    }
    print(json.dumps(results["meta"], indent=1), flush=True)
    failed = []
    for name in arguments.only:
        start = clock.time()
        try:
            results[name] = SECTIONS[name]()
        except Exception:  # the other sections are still worth having
            results[name] = {"error": traceback.format_exc()}
            failed.append(name)
            print(results[name]["error"], flush=True)
        print(f"{name}: {clock.time() - start:.0f} s", flush=True)
        # after every section, so that a killed job leaves what it has
        os.makedirs(os.path.dirname(os.path.abspath(arguments.out)), exist_ok=True)
        with open(arguments.out, "w") as output:
            json.dump(results, output, indent=1)
    print(f"wrote {arguments.out}{f'; FAILED: {failed}' if failed else ''}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
