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
