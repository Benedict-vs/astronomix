"""
Which programs of the VL2 step fault on a GPU with ``CUDA_ERROR_MISALIGNED_ADDRESS``?

The compiled ``jax.jvp`` of one VL2 step (3D, native stages, PLM, float64) of
``pytests/port/test_vl2_ppm_reverse_mode.py::test_forward_mode_equals_finite_differences[3d-native-plm]`` ends with
that error on an H200 (jax 0.10.1), every time; the test compiles with non-default XLA options (``FAST`` below). The
error destroys the CUDA context, so every case here runs in a process of its own. Groups of cases (``--groups``):

* ``compile``: the test itself and its program, with the test's options, with JAX's defaults, with each option alone,
  with optimisation level 1 and with an unoptimised assembler step only;
* ``functions``: the step alone, its forward and its reverse mode;
* ``physics``: the forward mode with one setting changed at a time (precision, dimension, grid, reconstruction, Riemann
  solver, boundary, flux correction, stage backend);
* ``libraries``: the same step of clean upstream and of the fork's old main;
* ``stages``: the forward mode of the parts of the step;
* ``environment``: XLA flags at run time (command buffers, autotuning);
* ``dump``: the faulting program once more with blocking launches, logging and XLA's dump (HLO, LLVM IR, PTX);
* ``reduce``: the faulting program as a flat list of primitive operations, cut from both ends and then operation by
  operation to the smallest list that still faults (written as a jaxpr, as StableHLO and with its inputs, which is all
  a reproducer without astronomix needs).

One line per case: ``OK`` with the largest tangent and the difference to the CPU reference, ``WRONG`` (finished, but
far from the reference) or ``FAULT`` with the error. ``--early-stop`` leaves out what cannot tell anything any more:
the variants with the test's options once those options turn out not to fault, and the last two groups without a fault.

    # once, on the CPU
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python port/gpu_diag/plm_jvp_fault.py --output DIR --write-cpu-reference
    # on the card given by CUDA_VISIBLE_DEVICES (small arrays, no preallocation)
    CUDA_VISIBLE_DEVICES=<n> python port/gpu_diag/plm_jvp_fault.py --output DIR --early-stop

Leave ``JAX_PLATFORMS`` unset on the GPU (the reduction computes its inputs on the CPU device of the same process).
The case ``test_itself`` needs pytest on ``PYTHONPATH``.
"""

# general
import argparse
import concurrent.futures
import importlib.util
import json
import os
import subprocess
import sys
import time as clock

# numerics
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPOSITORY = os.path.dirname(os.path.dirname(HERE))
LIBRARIES = {
    "port": REPOSITORY,
    "upstream": "/export/scratch/bschuber/worktrees/port_up_ref2",
    "main": "/export/home/bschuber/astronomix",
}

#: The compiler options of the test (``_FAST_COMPILE``) and the variants.
FAST = {"xla_backend_optimization_level": 0, "xla_llvm_disable_expensive_passes": True}
COMPILERS = {
    "fast": FAST,
    "default": None,
    "level0": {"xla_backend_optimization_level": 0},
    "level1": {"xla_backend_optimization_level": 1},
    "noexpensive": {"xla_llvm_disable_expensive_passes": True},
    "ptxas0": {"xla_gpu_disable_gpuasm_optimizations": True},
}

#: The program of the test.
BASE = dict(
    function="jvp",
    compiler="fast",
    x64=True,
    cells=(16, 16, 8),
    reconstruction="plm",
    riemann="hllc",
    boundary="periodic",
    correction=True,
    backend="native",
    library="port",
)

#: One setting changed at a time.
PHYSICS = {
    "float32": dict(x64=False),
    "1d": dict(cells=(128,)),
    "2d": dict(cells=(16, 16)),
    "cells_8_8_8": dict(cells=(8, 8, 8)),
    "cells_24_16_12": dict(cells=(24, 16, 12)),
    "ppm": dict(reconstruction="ppm"),
    "donor": dict(reconstruction="donor"),
    "hll": dict(riemann="hll"),
    "ghost_cells": dict(boundary="diode"),
    "no_correction": dict(correction=False),
    "pallas_interpret": dict(backend="pallas"),
}

STAGES = ("reconstruction", "conversion", "fluxes", "flux_update", "predictor", "corrector")

#: What ``WRONG`` means: the median of the relative differences to the CPU reference.
MEDIAN_LIMIT = {True: 1e-8, False: 1e-2}

#: Extra environment of the ``environment`` and ``dump`` cases.
NO_COMMAND_BUFFER = "--xla_gpu_enable_command_buffer="
VERBOSE = {
    "CUDA_LAUNCH_BLOCKING": "1",
    "TF_CPP_MIN_LOG_LEVEL": "0",
    "TF_CPP_VMODULE": "kernel_thunk=3,cuda_stream=3,cuda_executor=2,gpu_executable=2",
}


# -------------------------------------------------------------
# =================== ↓ Programs (worker) ↓ ===================
# -------------------------------------------------------------


def _strong_states(num_cells):
    """The states of ``pytests/port/_ppm_cases.py`` of this checkout (plain NumPy, for every library)."""
    path = os.path.join(REPOSITORY, "pytests", "port", "_ppm_cases.py")
    specification = importlib.util.spec_from_file_location("_ppm_cases", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module, *module.strong_states((*num_cells, 1, 1)[:3])


def _problem(case):
    """``(config, registry, params, state, time step)`` of a case, in the API of its library."""
    import jax.numpy as jnp

    import astronomix as ax
    from astronomix.option_classes import simulation_config as options
    from astronomix.time_stepping._utils import _pad

    num_cells = tuple(case["cells"])
    dimensionality = len(num_cells)
    boundary = {"periodic": options.PERIODIC_BOUNDARY, "diode": getattr(options, "OPEN_BOUNDARY_DIODE", None)}[
        case["boundary"]
    ]
    axis_boundary = options.BoundarySettings1D(boundary, boundary)
    if dimensionality == 1:
        grid = dict(num_cells=num_cells[0], box_size=num_cells[0] / 16.0, boundary_settings=axis_boundary)
    else:
        grid = dict(
            num_cells=options.StaticIntVector(*(num_cells + (-1,))[:3]),
            box_size=options.StaticFloatVector(*(n / 16.0 for n in (num_cells + (16,))[:3])),
            boundary_settings=options.BoundarySettings(*[axis_boundary] * dimensionality),
        )
    riemann = {"hllc": options.HLLC, "hll": options.HLL}[case["riemann"]]
    if case["library"] == "main":
        scheme = dict(
            time_integrator=options.VL2,
            riemann_solver=riemann,
            limiter=options.PPM if case["reconstruction"] == "ppm" else options.VAN_LEER,
            first_order_fallback=case["reconstruction"] == "donor",
            first_order_flux_correction=case["correction"],
        )
    else:
        reconstruction = {"plm": "PIECEWISE_LINEAR", "ppm": "PIECEWISE_PARABOLIC", "donor": "DONOR_CELL"}
        scheme = dict(
            solver_config=options.FVSolverConfig(
                time_integrator=options.VL2,
                riemann_solver=riemann,
                reconstruction=getattr(options, reconstruction[case["reconstruction"]]),
                limiter=options.VAN_LEER,
                first_order_flux_correction=case["correction"],
            )
        )
    backend = options.BackendConfig(backend=options.NATIVE_JAX)
    if case["backend"] == "pallas":
        backend = options.BackendConfig(
            backend=options.PALLAS, pallas_interpret=True, pallas_block_shape=(4, 4, 8)[-dimensionality:]
        )
    config = options.SimulationConfig(
        **grid,
        **scheme,
        dimensionality=dimensionality,
        solver_mode=options.FINITE_VOLUME,
        positivity_config=options.PositivityConfig(per_step_mode=options.POSITIVITY_HARD_FLOOR),
        backend_config=backend,
        progress_bar=False,
    )
    registered_variables = ax.get_registered_variables(config)
    config = ax.finalize_config(config, (registered_variables.num_vars, *num_cells))

    module, states, time_steps = _strong_states(num_cells)
    density, velocity, pressure = states["cold"]
    interior = (slice(None),) * dimensionality + (0,) * (3 - dimensionality)
    state = ax.construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=jnp.asarray(density[interior]),
        gas_pressure=jnp.asarray(pressure[interior]),
        **{f"velocity_{name}": jnp.asarray(row[interior]) for name, row in zip("xyz"[:dimensionality], velocity)},
    )
    if config.num_ghost_cells:
        state = _pad(state, config)
    params = ax.SimulationParams(
        gamma=module.STRONG_GAMMA,
        minimum_density=module.STRONG_DENSITY_FLOOR,
        minimum_pressure=module.STRONG_PRESSURE_FLOOR,
    )
    return config, registered_variables, params, state, jnp.asarray(time_steps["cold"], state.dtype)


def _step_function(case, config, registered_variables, params):
    """``step(state, time step, gamma)`` of the library of the case."""
    if case["library"] == "main":
        from astronomix._finite_volume._state_evolution._van_leer_integrator import _evolve_state_vl2 as vl2_step
    else:
        from astronomix._finite_volume._integrators import vl2_step
    return lambda state, time_step, gamma: vl2_step(
        state, time_step, gamma, config, params, None, registered_variables
    )


def _stage_function(name, config, registered_variables, params):
    """A part of the step as a function of the same inputs (this checkout and upstream)."""
    from astronomix._finite_volume import _stage
    from astronomix._finite_volume._reconstruction import _reconstructed_face_states

    scheme = config.solver_config
    options = (config, params, registered_variables)
    axes = tuple(range(1, config.dimensionality + 1))

    def conserved(state, gamma):
        return _stage._conserved_from_primitive(state, gamma, config, registered_variables)

    def reconstruction(state, time_step, gamma):
        return [
            _reconstructed_face_states(state, axis, scheme.reconstruction, scheme.limiter) for axis in axes
        ]

    def conversion(state, time_step, gamma):
        return _stage._primitive_from_conserved(
            time_step * conserved(state, gamma), gamma, config, params, registered_variables
        )

    def fluxes(state, time_step, gamma):
        return _stage._fluxes_per_axis(
            state, axes, scheme.reconstruction, scheme.riemann_solver, gamma, None, *options
        )

    def flux_update(state, time_step, gamma):
        base = conserved(state, gamma)
        return _stage._flux_update(state, base, time_step, scheme.reconstruction, None, gamma, *options)[0]

    def stage(kind):
        def evaluate(state, time_step, gamma):
            base = conserved(state, gamma)
            return _stage.fv_stage(state, base, time_step, kind, None, None, gamma, *options)[0]

        return evaluate

    from astronomix import DONOR_CELL

    return {
        "reconstruction": reconstruction,
        "conversion": conversion,
        "fluxes": fluxes,
        "flux_update": flux_update,
        "predictor": stage(DONOR_CELL),
        "corrector": stage(scheme.reconstruction),
    }[name]


def _program(case):
    """The function of a case and its arguments (the directions are those of the test)."""
    import jax
    import jax.numpy as jnp

    config, registered_variables, params, state, time_step = _problem(case)
    gamma = jnp.asarray(params.gamma, state.dtype)
    inputs = (state, time_step, gamma)
    direction = np.random.default_rng(5).normal(size=state.shape) * np.abs(np.asarray(state))
    tangents = (jnp.asarray(direction, state.dtype), 0.1 * time_step, 0.1 * gamma)
    kind, _, stage = case["function"].partition(":")
    if stage:
        step = _stage_function(stage, config, registered_variables, params)
    else:
        step = _step_function(case, config, registered_variables, params)
    if kind == "step":
        return (lambda inputs: step(*inputs)), (inputs,)
    if kind == "jvp":
        return (lambda inputs, tangents: jax.jvp(step, inputs, tangents)[1]), (inputs, tangents)
    weights = jnp.asarray(np.random.default_rng(6).normal(size=state.shape), state.dtype)
    return (
        lambda inputs, weights: jax.grad(lambda inputs: jnp.sum(step(*inputs) * weights))(inputs),
        (inputs, weights),
    )


def _compile(function, arguments, compiler):
    """The compiled program with the options of ``COMPILERS``."""
    import jax

    lowered = jax.jit(function).lower(*arguments)
    options = COMPILERS[compiler]
    return lowered, lowered.compile() if options is None else lowered.compile(compiler_options=options)


def _relative_difference(value, reference):
    """Per value, relative to the reference plus a thousandth of the largest value of its variable (as the test).

    A value that is not finite in both counts as equal, in one of the two as infinitely different."""
    value, reference = np.asarray(value, np.float64), np.asarray(reference, np.float64)
    finite = np.isfinite(reference)
    axes = tuple(range(1, reference.ndim)) if reference.ndim > 1 else None
    largest = np.max(np.where(finite, np.abs(reference), 0.0), axis=axes, keepdims=reference.ndim > 1)
    scale = np.where(finite, np.abs(reference), 0.0) + 1e-3 * largest
    with np.errstate(invalid="ignore"):
        difference = np.abs(value - reference) / np.where(scale > 0.0, scale, 1.0)
    difference = np.where(finite, difference, np.where(np.isfinite(value), np.inf, 0.0))
    return np.nan_to_num(difference, nan=np.inf).ravel()


def _reference_name(case):
    """The physics of a case (not how it is compiled)."""
    parts = [case[key] for key in ("library", "function", "reconstruction", "riemann", "boundary", "backend")]
    parts += ["x64" if case["x64"] else "x32", "x".join(map(str, case["cells"])), f"fofc{int(case['correction'])}"]
    return "_".join(parts).replace(":", "-") + ".npz"


def run_case(case, output):
    """The worker: compile, run and compare one case; the result goes to its JSON file."""
    import jax

    import astronomix

    assert os.path.dirname(os.path.dirname(astronomix.__file__)) == LIBRARIES[case["library"]], astronomix.__file__
    if case["function"] == "test":
        tests = os.path.join(REPOSITORY, "pytests", "port")
        sys.path.insert(0, tests)
        import test_vl2_ppm_reverse_mode as module

        module.test_forward_mode_equals_finite_differences(module.NUM_CELLS, "native", "periodic", "plm")
        return {"note": "the test passes"}
    function, arguments = _program(case)
    started = clock.time()
    lowered, compiled = _compile(function, arguments, case["compiler"])
    result = {"compile_seconds": round(clock.time() - started, 1), "platform": jax.default_backend()}
    if case.get("save_stablehlo"):
        with open(os.path.join(output, case["name"] + ".stablehlo.txt"), "w") as file:
            file.write(lowered.as_text())
    leaves = [np.asarray(leaf) for leaf in jax.tree.leaves(compiled(*arguments))]
    result["largest"] = float(max(np.max(np.abs(leaf)) for leaf in leaves))
    result["non_finite"] = int(sum(np.sum(~np.isfinite(leaf)) for leaf in leaves))
    path = os.path.join(output, "reference", _reference_name(case))
    if case.get("write_reference"):
        np.savez(path, *leaves)
    elif os.path.exists(path):
        with np.load(path) as reference:
            differences = np.concatenate(
                [_relative_difference(leaf, reference[name]) for leaf, name in zip(leaves, reference.files, strict=True)]
            )
        result["difference_max"] = float(np.max(differences))
        result["difference_median"] = float(np.median(differences))
    return result


# -------------------------------------------------------------
# =================== ↑ Programs (worker) ↑ ===================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ================== ↓ Flat program (worker) ↓ ================
# -------------------------------------------------------------


def _flat_equations(closed_jaxpr):
    """
    The equations of a jaxpr with the calls (``jit``, ``custom_jvp_call``) inlined.

    Returns:
        ``(equations, inputs, constants, outputs)``: an equation is ``(primitive, parameters, inputs, outputs)``; a
        value is named by an integer, a literal is ``("literal", value)``.
    """
    from jax.extend import core

    equations, constants, counter = [], {}, [0]

    def new_name():
        counter[0] += 1
        return counter[0]

    def visit(jaxpr, names):
        def name_of(atom):
            return ("literal", atom.val) if isinstance(atom, core.Literal) else names[atom]

        for equation in jaxpr.eqns:
            inputs = [name_of(atom) for atom in equation.invars]
            inner = equation.params.get("jaxpr", equation.params.get("call_jaxpr"))
            if equation.primitive.name in ("jit", "pjit", "custom_jvp_call", "custom_vjp_call", "closed_call"):
                inner_names = {}
                inner_jaxpr = getattr(inner, "jaxpr", inner)
                for variable, value in zip(inner_jaxpr.constvars, getattr(inner, "consts", ())):
                    inner_names[variable] = new_name()
                    constants[inner_names[variable]] = np.asarray(value)
                inner_names.update(zip(inner_jaxpr.invars, inputs, strict=True))
                names.update(zip(equation.outvars, visit(inner_jaxpr, inner_names), strict=True))
                continue
            outputs = [new_name() for _ in equation.outvars]
            names.update(zip(equation.outvars, outputs))
            equations.append((equation.primitive, equation.params, inputs, outputs))
        return [name_of(atom) for atom in jaxpr.outvars]

    names = {}
    for variable, value in zip(closed_jaxpr.jaxpr.constvars, closed_jaxpr.consts):
        names[variable] = new_name()
        constants[names[variable]] = np.asarray(value)
    inputs = [new_name() for _ in closed_jaxpr.jaxpr.invars]
    names.update(zip(closed_jaxpr.jaxpr.invars, inputs))
    return equations, inputs, constants, visit(closed_jaxpr.jaxpr, names)


def _evaluate(equations, values):
    """Evaluate equations in order, adding their results to the dictionary ``values``."""
    for primitive, parameters, inputs, outputs in equations:
        arguments = [name[1] if isinstance(name, tuple) else values[name] for name in inputs]
        results = primitive.bind(*arguments, **parameters)
        values.update(zip(outputs, results if primitive.multiple_results else [results]))
    return values


def run_window(case, output):
    """
    The worker of the reduction: the equations ``case["kept"]`` of the flat program as one compiled program. Its inputs
    are the values (computed on the CPU, one operation at a time) that the kept equations read and do not compute.
    ``case["last_only"]``: return the results of the last kept equation only, otherwise every result that the left-out
    equations or the caller need.
    """
    import jax

    function, arguments = _program(case)
    equations, input_names, constants, output_names = _flat_equations(jax.make_jaxpr(function)(*arguments))
    if case.get("count_only"):
        return {"num_equations": len(equations)}

    store = os.path.join(output, f"flat_values_{len(equations)}.npz")
    if not os.path.exists(store):
        with jax.default_device(jax.devices("cpu")[0]):
            values = {name: np.asarray(value) for name, value in constants.items()}
            values.update(zip(input_names, (np.asarray(leaf) for leaf in jax.tree.leaves(arguments))))
            _evaluate(equations, values)
        temporary = f"{store}.{os.getpid()}.npz"
        np.savez(temporary, **{str(name): np.asarray(value) for name, value in values.items()})
        os.replace(temporary, store)
    kept = sorted(case["kept"])
    window = [equations[index] for index in kept]
    computed = {name for equation in window for name in equation[3]}
    needed = [name for equation in window for name in equation[2] if not isinstance(name, tuple)]
    outside = [name for name in dict.fromkeys(needed) if name not in computed]
    if case["last_only"]:
        returned = list(window[-1][3])
    else:
        kept_set = set(kept)
        used = {name for index, equation in enumerate(equations) if index not in kept_set for name in equation[2]
                if not isinstance(name, tuple)}
        used |= {name for name in output_names if not isinstance(name, tuple)}
        returned = [name for equation in window for name in equation[3] if name in used]
    with np.load(store) as stored:
        window_inputs = [stored[str(name)] for name in outside]
        expected = [stored[str(name)] for name in returned]

    def program(*window_arguments):
        values = _evaluate(window, dict(zip(outside, window_arguments)))
        return [values[name] for name in returned]

    if case.get("save"):
        prefix = os.path.join(output, case["name"])
        with open(prefix + ".jaxpr.txt", "w") as file:
            file.write(str(jax.make_jaxpr(program)(*window_inputs)))
        with open(prefix + ".stablehlo.txt", "w") as file:
            file.write(jax.jit(program).lower(*window_inputs).as_text())
        np.savez(prefix + ".inputs.npz", *window_inputs)
    result = {"num_equations": len(window), "num_inputs": len(outside), "num_outputs": len(returned)}
    pretended = case.get("pretend_fault")
    if pretended and set(range(pretended[0], pretended[1])) <= set(kept):
        raise RuntimeError("CUDA_ERROR_MISALIGNED_ADDRESS (pretended)")
    _, compiled = _compile(program, window_inputs, case["compiler"])
    results = [np.asarray(value) for value in compiled(*window_inputs)]
    differences = [
        np.max(_relative_difference(value, reference), initial=0.0)
        for value, reference in zip(results, expected)
        if reference.dtype.kind == "f" and reference.size
    ]
    result["difference_max"] = float(max(differences, default=0.0))
    return result


# -------------------------------------------------------------
# ================== ↑ Flat program (worker) ↑ ================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ======================== ↓ Driver ↓ =========================
# -------------------------------------------------------------


def make_case(name, environment=None, **settings):
    """A case: the program of the test with other settings."""
    return {**BASE, **settings, "name": name, "environment": environment or {}}


def launch(case, arguments):
    """Run one case in a process of its own and print its line."""
    output = arguments.output
    case_path = os.path.join(output, case["name"] + ".case.json")
    result_path = os.path.join(output, case["name"] + ".result.json")
    log_path = os.path.join(output, case["name"] + ".log")
    with open(case_path, "w") as file:
        json.dump(case, file)
    if os.path.exists(result_path):
        os.remove(result_path)
    environment = dict(os.environ)
    environment.update(
        PYTHONPATH=os.pathsep.join([LIBRARIES[case["library"]], os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep),
        PYTHONDONTWRITEBYTECODE="1",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        JAX_ENABLE_X64="1" if case["x64"] else "0",
    )
    extra = dict(case["environment"])
    extra_flags = extra.pop("XLA_FLAGS", "")
    environment.update(extra)
    environment["XLA_FLAGS"] = f"{environment.get('XLA_FLAGS', '')} {extra_flags}".strip()
    started = clock.time()
    with open(log_path, "w") as log:
        try:
            subprocess.run(
                [sys.executable, os.path.abspath(__file__), "--output", output, "--worker", case_path],
                stdout=log, stderr=subprocess.STDOUT, env=environment, timeout=arguments.timeout, check=False,
            )
        except subprocess.TimeoutExpired:
            pass
    result = {"status": "NO RESULT", "error": f"no result within {arguments.timeout} s or the process died"}
    if os.path.exists(result_path):
        with open(result_path) as file:
            result = json.load(file)
    else:
        with open(log_path, errors="replace") as file:
            if "CUDA_ERROR" in file.read():
                result = {"status": "FAULT", "error": "a CUDA error and no result, see the log"}
    result["seconds"] = round(clock.time() - started, 1)
    details = " ".join(f"{key}={value:.3g}" if isinstance(value, float) else f"{key}={value}"
                       for key, value in result.items() if key not in ("status", "platform"))
    print(f"{result['status']:9s} {case['name']:42s} {details}", flush=True)
    with open(os.path.join(output, "summary.jsonl"), "a") as file:
        file.write(json.dumps({"case": case, "result": result}) + "\n")
    return result


def is_fault(result):
    """Whether a case ended with a CUDA error (not with another exception or a timeout, which its line shows)."""
    return result["status"] == "FAULT"


def work(case_path, output):
    """The worker process: run the case, write the result, leave without JAX's teardown (it can hang on a dead
    context)."""
    with open(case_path) as file:
        case = json.load(file)
    try:
        result = run_window(case, output) if "kept" in case or "count_only" in case else run_case(case, output)
        median = result.get("difference_median", 0.0)
        result = {"status": "OK" if median <= MEDIAN_LIMIT[case["x64"]] else "WRONG", **result}
    except BaseException as error:  # noqa: BLE001 (reported, whatever it is)
        import traceback

        traceback.print_exc()
        text = " ".join(str(error).split())
        status = "FAULT" if "CUDA_ERROR" in text else "ERROR"
        result = {"status": status, "error": f"{type(error).__name__}: {text[:200]}"}
    with open(os.path.join(output, case["name"] + ".result.json"), "w") as file:
        json.dump(result, file)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def cases_of_group(group, compilers):
    """The cases of a group; ``compilers`` are the compiler settings its variants run with."""
    if group == "compile":
        return [make_case("test_itself", function="test")] + [
            make_case(f"compile_{name}", compiler=name) for name in COMPILERS
        ]
    if group == "functions":
        return [
            make_case(f"function_{function}_{compiler}", function=function, compiler=compiler)
            for function in ("step", "vjp")
            for compiler in compilers
        ]
    if group == "physics":
        return [
            make_case(f"physics_{name}_{compiler}", compiler=compiler, **settings)
            for compiler in compilers
            for name, settings in PHYSICS.items()
        ]
    if group == "libraries":
        return [
            make_case(f"library_{library}_{label}_{compiler}", library=library, compiler=compiler, correction=correction)
            for library in ("upstream", "main")
            for label, correction in (("corrected", True), ("plain", False))
            for compiler in compilers
        ]
    if group == "stages":
        return [
            make_case(f"stage_{stage}_{compiler}", function=f"jvp:{stage}", compiler=compiler)
            for compiler in compilers
            for stage in STAGES
        ]
    if group == "environment":
        return [
            make_case(f"environment_{name}_{compiler}", {"XLA_FLAGS": flags}, compiler=compiler)
            for compiler in compilers
            for name, flags in (("no_command_buffer", NO_COMMAND_BUFFER), ("no_autotuning", "--xla_gpu_autotune_level=0"))
        ]
    raise ValueError(group)


def reduce_program(case, arguments):
    """Cut the flat program of a faulting case to the smallest list of equations that still faults."""
    runs = [0]

    def attempt(kept, last_only=False, **settings):
        runs[0] += 1
        settings = {"pretend_fault": arguments.pretend_fault, **settings}
        name = settings.pop("name", f"reduce_{runs[0]:03d}_{len(kept)}equations")
        return is_fault(launch({**case, **settings, "name": name, "kept": list(kept), "last_only": last_only}, arguments))

    count = launch({**case, "name": "reduce_count", "count_only": True}, arguments)
    if "num_equations" not in count:
        return
    num_equations = count["num_equations"]
    if not attempt(range(num_equations)):
        print("reduce: the flat program (calls inlined) does not fault; see the dump instead")
        return
    # The shortest beginning that faults, then the shortest end of it (as if longer lists always fault).
    works, stop = 0, num_equations
    while stop - works > 1:
        middle = (works + stop) // 2
        works, stop = (works, middle) if attempt(range(middle)) else (middle, stop)
    start, fails = 0, stop
    while fails - start > 1:
        middle = (start + fails) // 2
        start, fails = (middle, fails) if attempt(range(middle, stop)) else (start, middle)
    kept = list(range(start, stop))
    last_only = attempt(kept, last_only=True)
    # Leave out blocks of equations (their results become inputs), halving the blocks.
    size = max(1, len(kept) // 2)
    while runs[0] < arguments.reduce_runs:
        position, removed = 0, False
        while position < len(kept) and runs[0] < arguments.reduce_runs:
            shorter = kept[:position] + kept[position + size:]
            if shorter and attempt(shorter, last_only=last_only):
                kept, removed = shorter, True
            else:
                position += size
        if size == 1 and not removed:
            break
        size = max(1, size // 2)
    attempt(kept, last_only=last_only, name="reduced", save=True)
    for compiler in COMPILERS:
        attempt(kept, last_only=last_only, name=f"reduced_{compiler}", compiler=compiler)
    print(f"reduce: {len(kept)} of {num_equations} equations fault: {kept}")
    with open(os.path.join(arguments.output, "reduced.jaxpr.txt")) as file:
        print(file.read())


def print_last_launches(output, name, num_lines=12):
    """The lines about kernels before the first CUDA error of a verbose log."""
    with open(os.path.join(output, name + ".log"), errors="replace") as file:
        lines = file.read().splitlines()
    first_error = next((index for index, line in enumerate(lines) if "CUDA_ERROR" in line), len(lines))
    kernel_lines = [
        line for line in lines[:first_error]
        if ("kernel" in line.lower() or "launch" in line.lower()) and " arg #" not in line and " res #" not in line
    ]
    print("dump: the last lines about kernels before the first error:")
    for line in kernel_lines[-num_lines:] + lines[first_error:first_error + 2]:
        print("   ", line[:300])


GROUPS = ("compile", "functions", "physics", "libraries", "stages", "environment", "dump", "reduce")


def drive(arguments):
    """Run the groups in order."""
    os.makedirs(os.path.join(arguments.output, "reference"), exist_ok=True)
    groups = arguments.groups or GROUPS
    results, cases = {}, {}

    def run_all(selected):
        with concurrent.futures.ThreadPoolExecutor(arguments.jobs) as pool:
            for case, result in zip(selected, pool.map(lambda case: launch(case, arguments), selected)):
                results[case["name"]], cases[case["name"]] = result, case

    if arguments.write_cpu_reference:
        references = {}
        for group in ("compile", "functions", "physics", "libraries", "stages"):
            for case in cases_of_group(group, ["fast"]):
                if case["function"] != "test":
                    case = {**case, "compiler": "fast", "write_reference": True, "name": "reference_" + case["name"]}
                    references.setdefault(_reference_name(case), case)
        run_all(list(references.values()))
        return

    compilers = ["fast", "default"]
    for group in groups:
        if group in ("dump", "reduce"):
            continue
        print(f"--- {group}", flush=True)
        run_all(cases_of_group(group, compilers))
        if group == "compile" and arguments.early_stop:
            # The variants run with the options that fault, and with the defaults, which every user of the library has.
            compilers = (["fast"] if is_fault(results["compile_fast"]) else []) + ["default"]

    faults = [name for name in results if is_fault(results[name]) and cases[name]["function"] != "test"]
    print(f"--- faults: {faults or 'none'}", flush=True)
    if not faults and arguments.early_stop:
        return
    # A fault with the default options matters most; among those with the same options a stage is smaller than a step.
    order = lambda name: (cases[name]["compiler"] != "default", ":" not in cases[name]["function"])  # noqa: E731
    target = cases[min(faults, key=order)] if faults else make_case("compile_fast")
    if "dump" in groups:
        print(f"--- dump of {target['name']}", flush=True)
        flags = f"--xla_dump_to={os.path.join(arguments.output, 'dump')} --xla_dump_hlo_as_text {NO_COMMAND_BUFFER}"
        launch({**target, "name": "dump", "save_stablehlo": True, "environment": {**VERBOSE, "XLA_FLAGS": flags}},
               arguments)
        print_last_launches(arguments.output, "dump")
    if "reduce" in groups:
        print(f"--- reduce {target['name']}", flush=True)
        reduce_program(target, arguments)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, help="folder of the references, logs and results")
    parser.add_argument("--write-cpu-reference", action="store_true", help="store the references (on the CPU)")
    parser.add_argument("--early-stop", action="store_true", help="leave out what cannot tell anything any more")
    parser.add_argument("--groups", nargs="+", choices=GROUPS)
    parser.add_argument("--timeout", type=float, default=600.0, help="seconds per case")
    parser.add_argument("--jobs", type=int, default=1, help="cases at a time (1 on a GPU)")
    parser.add_argument("--reduce-runs", type=int, default=70, help="largest number of runs of the reduction")
    parser.add_argument("--pretend-fault", type=int, nargs=2, help="(test of the reduction) equations that fault")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    arguments.output = os.path.abspath(arguments.output)
    if arguments.worker:
        work(arguments.worker, arguments.output)
    if arguments.write_cpu_reference and os.environ.get("JAX_PLATFORMS") != "cpu":
        parser.error("--write-cpu-reference needs JAX_PLATFORMS=cpu")
    drive(arguments)


if __name__ == "__main__":
    main()
