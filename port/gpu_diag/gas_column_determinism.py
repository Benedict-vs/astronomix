"""
Does the FUV gas column come out the same in every process on a GPU, and which way of writing it does?

Why: with the box-only column written as slice off the ghost cells, then ``jnp.sum``, a model-B restart was no longer
bit-identical to the uninterrupted run in 2 of 3 repeats of the driver smoke on one H200. The cause, known from
``run_horeka_launch_determinism.sh`` (job 134433) and measured here: XLA times two code generators for every fusion
that holds a reduction and keeps the faster one, anew in every process; the two add in a different order.

Result (one H200, 2026-12-22, commit 98ea70f1, 10 processes with default options): every form with a reduction gave
two results, up to 2.0e-7 apart in the column and 3.2e-8 in the pressure after one cooling update (slice_sum: column 9
+ 1 processes, cooling 6 + 4, a short driver run 7 + 3), main's whole_sum as well (column 9 + 1; its cooling and its
driver run were the same in this sample); the programs hold one of two generators accordingly. ``pairwise``, ``scan``
and ``cumsum`` gave one result everywhere. The driver's table of the optical depth, built with ``jnp.mean``, came out
in two variants (9 + 1). With ``--xla_gpu_autotune_level=0`` (3 processes) everything was the same. The library
therefore sums with ``_cooling.fixed_order_sum`` (``pairwise``) since; ``library`` is the present state.

It starts fresh processes one after the other (``--processes`` with the caller's XLA_FLAGS, then ``--controls`` with
``--xla_gpu_autotune_level=0`` added), all on the same input, and compares the bytes of their results. For every way of
writing the column (``CANDIDATES``), put in place of ``_cooling._gas_column``:

* ``column``: the column alone; ``disk``, ``slab``: the two terms that use it, as the library computes them; ``field``:
  the whole FUV field of model B;
* ``field_f64``: the field in float64, the precision of the chemistry runs; ``chemistry``: the field that
  ``react_chemistry`` hands to the reaction (small box of the chemistry tests, no network is solved);
* for the candidates of ``--full``: ``cooling``, the pressure after ``update_pressure_by_cooling``, and ``driver``, the
  state after a few steps (0.01 code units) of the driver's model B.

``driver inputs`` (every process also builds the parameters and the initial state of the driver itself): a restart builds
the parameters anew. A difference there is not one of the column. The results above do not depend on it: they use the
parameters of the first process. ``optical_depth``: the driver's table with the library's sum and with ``jnp.sum`` as
before, and the field of model B with the latter.

Reported per candidate and quantity: the number of distinct results over the processes, how many processes gave each,
and the largest difference between two of them, relative to the largest value; then the same evaluation repeated in one
process; then the code generator of every fusion with a reduction, as the compiled program names it. The work folder
keeps the compiled programs (``*.hlo.txt``) and XLA's autotuning choices (``autotune_*.txt``).

One GPU, float32, no preallocation; ``--state``: a final state of cgols.py at the grid of ``--dim`` (default: the
driver's initial state, built once)::

    CUDA_VISIBLE_DEVICES=<gpu> python port/gpu_diag/gas_column_determinism.py --work FRESH_DIR --state STATE.npy

Self-test on the CPU (one result each)::

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python port/gpu_diag/gas_column_determinism.py --work FRESH_DIR \\
        --dim 32 --processes 2 --controls 0
"""

# general
import argparse
import collections
import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
import time

# numerics
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CGOLS = os.path.join(_ROOT, "pytests", "self_gravity", "cgols")

#: The candidates and what they are (the functions: ``_candidates``).
CANDIDATES = {
    "library": "the library now: the ghost cells sliced off, then fixed_order_sum",
    "slice_sum": "(a) the ghost cells sliced off, then jnp.sum (the library until 98ea70f1)",
    "whole_sum": "(b) our main: jnp.sum of the whole axis, ghost cells included (revert_fuv_column.py)",
    "mask_sum": "(c) jnp.sum of the whole axis of density * mask",
    "minus_ghosts": "(d) sum of the whole axis minus the sums of the two ghost layers",
    "scan": "(e) the z layers added one after the other in a loop: no reduction, fixed order",
    "cumsum": "(e) the last element of jnp.cumsum",
    "dot": "(e) matrix product with a vector of ones",
}


# -------------------------------------------------------------
# ==================== one process ============================
# -------------------------------------------------------------


def _candidates():
    import jax
    import jax.numpy as jnp

    sys.path.insert(0, os.path.join(_ROOT, "port", "e2e"))
    from revert_fuv_column import main_gas_column

    from astronomix._modules._cooling._cooling import _gas_column

    def box(density, ghost):
        return density[..., ghost:-ghost] if ghost else density

    def slice_sum(density, spacing, ghost):
        return jnp.sum(box(density, ghost), axis=-1, keepdims=True) * spacing

    def mask_sum(density, spacing, ghost):
        cells = density.shape[-1]
        inside = np.zeros(cells)
        inside[ghost : cells - ghost] = 1.0
        return jnp.sum(density * jnp.asarray(inside, density.dtype), axis=-1, keepdims=True) * spacing

    def minus_ghosts(density, spacing, ghost):
        whole = jnp.sum(density, axis=-1, keepdims=True)
        if ghost:
            whole = whole - jnp.sum(density[..., :ghost], axis=-1, keepdims=True)
            whole = whole - jnp.sum(density[..., -ghost:], axis=-1, keepdims=True)
        return whole * spacing

    def scan(density, spacing, ghost):
        cells = box(density, ghost)

        def add(k, total):
            return total + jax.lax.dynamic_index_in_dim(cells, k, axis=-1, keepdims=True)

        return jax.lax.fori_loop(0, cells.shape[-1], add, jnp.zeros_like(cells[..., :1])) * spacing

    def cumsum(density, spacing, ghost):
        return jnp.cumsum(box(density, ghost), axis=-1)[..., -1:] * spacing

    def dot(density, spacing, ghost):
        cells = box(density, ghost)
        return (cells @ jnp.ones(cells.shape[-1], cells.dtype))[..., None] * spacing

    return dict(library=_gas_column, slice_sum=slice_sum, whole_sum=main_gas_column, mask_sum=mask_sum,
                minus_ghosts=minus_ghosts, scan=scan, cumsum=cumsum, dot=dot)  # fmt: skip


def _reduction_fusions(text):
    """``{description: count}`` of the instructions of a compiled program that hold a reduction: opcode, fusion kind
    and the backend configuration, which names the code generator."""
    found = collections.Counter()
    bodies = {}
    for block in re.split(r"\n\n+", text):
        head = re.match(r"\s*(?:ENTRY )?%?([\w.\-]+) ", block)
        if head:
            bodies[head.group(1)] = block
    reduction = re.compile(r"= \S+ (?:reduce|reduce-window)\(")
    for name, block in bodies.items():
        for line in block.splitlines():
            called = re.search(r" fusion\(.*calls=%?([\w.\-]+)", line)
            if called and reduction.search(bodies.get(called.group(1), "")):
                kind = re.search(r"kind=(\w+)", line)
                config = re.search(r'"fusion_backend_config":(\{.*?\})', line)
                found[f"fusion {kind.group(1) if kind else '?'} {config.group(1) if config else 'no config'}"] += 1
            elif reduction.search(line) and not name.startswith(("fused_", "wrapped_")):
                found["reduction outside a fusion"] += 1
    return dict(found)


def _child(arguments):
    os.makedirs(arguments.child, exist_ok=True)
    os.chdir(arguments.child)
    # the driver writes beside its own file: a link in this folder
    os.symlink(os.path.join(_CGOLS, "cgols.py"), "cgols.py")
    sys.path[:0] = [os.getcwd(), os.path.join(_ROOT, "pytests", "port")]
    import cgols
    import jax
    import jax.numpy as jnp

    import astronomix
    from astronomix._modules._cooling import _cooling as cooling
    from astronomix._modules._cooling.cooling_options import FUV_ATTENUATION_SLAB
    from astronomix.data_classes.simulation_helper_data import get_helper_data
    from astronomix.option_classes.simulation_config import SimulationConfig

    time_integration = importlib.import_module("astronomix.time_stepping.time_integration")
    assert os.path.realpath(astronomix.__file__).startswith(os.path.realpath(_ROOT)), astronomix.__file__

    state, config, params, registry = cgols.build_initial_conditions()
    leaves, structure = jax.tree_util.tree_flatten_with_path(params)
    own = {jax.tree_util.keystr(path): np.asarray(leaf) for path, leaf in leaves}
    own["initial state"] = np.asarray(state)
    inputs = os.path.join(arguments.work, "inputs.npz")
    if not os.path.exists(inputs):
        np.savez(inputs, **own)
    shared = np.load(inputs)
    params = structure.unflatten(
        jnp.asarray(shared[jax.tree_util.keystr(path)]) if isinstance(leaf, jax.Array) else leaf
        for path, leaf in leaves
    )
    state = np.load(arguments.state) if arguments.state else shared["initial state"]
    if state.shape != own["initial state"].shape:
        raise SystemExit(f"the state {state.shape} is not on the grid of the driver {own['initial state'].shape}")
    state = jnp.asarray(state.astype(own["initial state"].dtype))
    config = config._replace(
        return_snapshots=False, activate_snapshot_callback=False, progress_bar=False,
        snapshot_storage_mode=SimulationConfig().snapshot_storage_mode,
    )  # fmt: skip
    start = arguments.time
    ghost, options, source = config.num_ghost_cells, config.cooling_config, params.cooling_params.fuv_source_params
    padded = time_integration._prepare_padded_state(state, config, params, registry)
    helper_data = get_helper_data(config, None, padded=True)
    box = (slice(ghost, -ghost),) * 3
    results, programs, repeats = {}, {}, []

    def evaluate(name, function, *inputs):
        compiled = jax.jit(function).lower(*inputs).compile()
        first, second = np.asarray(compiled(*inputs)), np.asarray(compiled(*inputs))
        if first.tobytes() != second.tobytes():
            repeats.append(name)
        results[name] = first
        text = compiled.as_text()
        programs[name] = _reduction_fusions(text)
        with open(f"{name}.hlo.txt", "w") as output:
            output.write(text)

    results["input/padded state"] = np.asarray(padded)
    full = arguments.full.split(",")
    for name, column in _candidates().items():
        cooling._gas_column = column
        jax.clear_caches()
        density, pressure = padded[registry.density_index], padded[registry.pressure_index]
        spacing = helper_data.cell_centers_z[1] - helper_data.cell_centers_z[0]
        evaluate(f"{name}.column", lambda rho: column(rho, spacing, ghost)[..., 0], density)
        evaluate(f"{name}.disk", lambda rho: cooling.fuv_disk_field(rho, source, spacing, ghost)[..., 0], density)
        evaluate(
            f"{name}.slab",
            lambda rho, p: cooling.fuv_attenuation_factor(rho, p, source, FUV_ATTENUATION_SLAB, spacing, ghost)[..., 0],
            density, pressure,
        )  # fmt: skip

        def field(rho, p, centres=helper_data, sources=source):
            return cooling.fuv_radiation_field(
                rho, p, sources, options.fuv_attenuation, options.fuv_disk_source, centres, start, ghost
            )[box]

        evaluate(f"{name}.field", field, density, pressure)
        with jax.enable_x64(True):
            evaluate(f"{name}.field_f64", field, density.astype(jnp.float64), pressure.astype(jnp.float64))
            evaluate(f"{name}.chemistry", *_chemistry_radiation())
        if name == "library":
            tables = {"library": cgols.build_fuv_los_tau_table()["los_tau_table"]}
            in_fixed_order = cgols.fixed_order_sum
            cgols.fixed_order_sum = lambda values: jnp.sum(values, axis=-1, keepdims=True)
            tables["jnp_sum"] = cgols.build_fuv_los_tau_table()["los_tau_table"]
            cgols.fixed_order_sum = in_fixed_order
            results.update({f"optical_depth.{which}": np.asarray(table) for which, table in tables.items()})
            results["optical_depth.field"] = np.asarray(jax.jit(
                lambda rho, p, table: field(rho, p, helper_data, source._replace(los_tau_table=table))
            )(density, pressure, tables["jnp_sum"]))  # fmt: skip
        if name not in full:
            continue

        def cooled(primitive_state):
            return cooling.update_pressure_by_cooling(
                primitive_state, registry, options, params, 7.5e-4, grid_spacing=config.grid_spacing,
                helper_data=helper_data, time=start, backend_config=config.backend_config, num_ghost_cells=ghost,
            )[registry.pressure_index][box]  # fmt: skip

        evaluate(f"{name}.cooling", cooled, padded)
        run_params = params._replace(t_start=start, t_end=start + arguments.interval)
        results[f"{name}.driver"] = np.asarray(
            time_integration.time_integration(jnp.array(state), config, run_params, registry)
        )

    np.savez("results.npz", **results)
    record = dict(
        inputs={name: hashlib.sha1(value.tobytes()).hexdigest() for name, value in own.items() if value.ndim},
        programs=programs, repeats=repeats, device=str(jax.devices()[0].device_kind), jax=jax.__version__,
        layers=ghost, shape=list(state.shape), dtype=str(state.dtype), flags=os.environ.get("XLA_FLAGS", ""),
    )  # fmt: skip
    with open("record.json", "w") as output:
        json.dump(record, output, indent=1)


def _chemistry_radiation():
    """A function of the padded state whose result is the radiation that ``react_chemistry`` hands to the reaction (the
    reaction itself is replaced), and that state: the inflow problem of the chemistry tests with the CGOLS-like
    sources."""
    import _chemistry_cases as cases
    import jax.numpy as jnp

    from astronomix import finalize_config
    from astronomix._modules._chemistry import _reaction_step
    from astronomix._modules._cooling.cooling_options import FUV_ATTENUATION_LINE_OF_SIGHT, FUVSourceParams
    from astronomix.data_classes.simulation_helper_data import _helper_data_requirements, get_helper_data

    time_integration = importlib.import_module("astronomix.time_stepping.time_integration")
    state, config, params, registry = cases.boundary_problem("inflow")
    config = config._replace(chemistry_config=config.chemistry_config._replace(
        chemistry_step_target=0.0, radiation_field_per_cell=True, radiation_attenuation=FUV_ATTENUATION_LINE_OF_SIGHT,
        radiation_disk_source=True,
    ))  # fmt: skip
    # the sources of test_chemistry_port.py (that module needs pytest)
    sources = FUVSourceParams(
        source_positions=jnp.asarray([[0.3, 0.4, 0.5]]), source_weights=jnp.ones((1,)), softening_length=0.2,
        luminosity_times=jnp.asarray([0.0, 0.01]), luminosity_values=jnp.asarray([3.0, 30.0]), background=0.0024,
        dust_opacity=1.0, disk_sfr_coefficient=1.0, disk_sfr_index=1.4,
        los_tau_table=jnp.asarray(np.linspace(0.0, 1.5, 6)[:, None] * np.asarray([0.2, 1.0, 0.2])[None, :]),
        los_r_spacing=0.2, los_z_min=-0.5, los_z_spacing=0.5,
    )  # fmt: skip
    params = params._replace(chemistry_params=params.chemistry_params._replace(fuv_source_params=sources))
    config = finalize_config(config, state.shape)
    helper_data = get_helper_data(config, None, padded=True, requirements=_helper_data_requirements(config))
    padded = time_integration._prepare_padded_state(state, config, params, registry)
    # density differences between the cells, so that the order of a sum matters
    noise = np.random.default_rng(1).uniform(0.5, 2.0, padded.shape[1:])
    padded = padded.at[registry.density_index].multiply(jnp.asarray(noise, padded.dtype))

    def radiation_as_density(state, registered_variables, chemistry_config, params, time_step, accumulated, radiation):
        return state.at[registered_variables.density_index].set(radiation)

    def radiation(padded):
        original = _reaction_step.update_chemistry
        _reaction_step.update_chemistry = radiation_as_density
        try:
            reacted = _reaction_step.react_chemistry(
                padded, jnp.asarray(0.002), config, params, helper_data, registry, jnp.asarray(0.01), None
            )
        finally:
            _reaction_step.update_chemistry = original
        return reacted[registry.density_index]

    return radiation, padded


# -------------------------------------------------------------
# ==================== the comparison =========================
# -------------------------------------------------------------


def _compare(folders, report):
    records = [json.load(open(os.path.join(folder, "record.json"))) for folder in folders]
    results = [np.load(os.path.join(folder, "results.npz")) for folder in folders]
    first = records[0]
    report(f"{first['device']}, jax {first['jax']}, state {first['shape']} {first['dtype']}, {first['layers']} ghost "
           f"layers, XLA_FLAGS={first['flags']!r}")  # fmt: skip

    varying = [name for name in first["inputs"] if len({record["inputs"][name] for record in records}) > 1]
    report(f"driver inputs, built by every process: {len(first['inputs']) - len(varying)} arrays the same in all, "
           f"different: {varying or 'none'}")  # fmt: skip
    repeats = sorted({name for record in records for name in record["repeats"]})
    report(f"the same compiled program run twice in a process: {f'DIFFERENT for {repeats}' if repeats else 'equal'}")

    report(f"{'candidate':<14}{'quantity':<12}{'distinct':>9}  {'processes per result':<22}largest difference")
    for name in results[0].files:
        values = [result[name] for result in results]
        counts = collections.Counter(value.tobytes() for value in values)
        largest = max(
            np.max(np.abs(a.astype(np.float64) - b)) / max(np.max(np.abs(a)), np.finfo(np.float32).tiny)
            for a in values for b in values
        )  # fmt: skip
        candidate, _, quantity = name.replace("/", ".").partition(".")
        per_result = "+".join(str(n) for _, n in counts.most_common())
        report(f"{candidate:<14}{quantity:<12}{len(counts):>9}  {per_result:<22}{largest:.1e}")

    report("fusions with a reduction in the compiled programs (processes: what they hold):")
    for name in first["programs"]:
        kinds = collections.Counter(json.dumps(record["programs"][name], sort_keys=True) for record in records)
        for kind, number in kinds.most_common():
            report(f"  {name:<24} {number}: {kind if kind != '{}' else 'none'}")

    # what the candidates change in the value (first process)
    report("against the library, first process, largest relative difference:")
    for name in CANDIDATES:
        texts = []
        for quantity in ("column", "field", "cooling", "driver"):
            if f"{name}.{quantity}" in results[0].files:
                a, b = (results[0][f"{which}.{quantity}"].astype(np.float64) for which in ("library", name))
                texts.append(f"{quantity} {np.max(np.abs(a - b)) / np.max(np.abs(a)):.1e}")
        report(f"  {name:<14}{', '.join(texts)}")
    table, before = (results[0][f"optical_depth.{which}"].astype(np.float64) for which in ("library", "jnp_sum"))
    report(f"  optical depth with jnp.sum: at most {np.max(np.abs(table - before)):.1e} of {np.max(table):.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", required=True, help="a fresh folder for the processes and the report")
    parser.add_argument("--processes", type=int, default=6, help="processes with the caller's XLA_FLAGS")
    parser.add_argument("--controls", type=int, default=3, help="processes with --xla_gpu_autotune_level=0 added")
    parser.add_argument("--dim", type=int, default=64, help="CGOLS_DIM")
    parser.add_argument("--state", help="a final state of cgols.py (.npy, no ghost cells) at that grid")
    parser.add_argument("--time", type=float, default=0.6136, help="time of the state, code units (6 Myr)")
    parser.add_argument("--interval", type=float, default=0.01, help="length of the driver run, code units")
    parser.add_argument("--full", default="library,slice_sum,whole_sum", help="candidates with cooling and driver")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.child:
        return _child(arguments)

    cpu = os.environ.get("JAX_PLATFORMS") == "cpu"
    if not cpu and len([gpu for gpu in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if gpu]) != 1:
        raise SystemExit("set CUDA_VISIBLE_DEVICES to one free GPU (or JAX_PLATFORMS=cpu for the self-test)")
    arguments.work = os.path.abspath(arguments.work)
    os.makedirs(arguments.work)  # fails if it exists
    environment = {name: value for name, value in os.environ.items() if not name.startswith(("CGOLS_", "SLURM_"))}
    environment.update(
        PYTHONPATH=os.pathsep.join([_ROOT, os.path.join(_CGOLS, "gpuq", "autocvd_shim")]),
        PYTHONDONTWRITEBYTECODE="1", XLA_PYTHON_CLIENT_PREALLOCATE="false",
        CGOLS_DIM=str(arguments.dim), CGOLS_IC_MODE="insitu", CGOLS_RUN_TAG="_portcolumn",
        CGOLS_DISTRIBUTED="0", CGOLS_PALLAS_INTERPRET=str(int(cpu)), CGOLS_COOLING="1", CGOLS_COOLING_DT_LIMIT="0",
        CGOLS_COOLING_SUBCYCLES="32",
    )  # fmt: skip
    environment.pop("ASTRONOMIX_DIAG_LOG", None)

    failed = False
    with open(os.path.join(arguments.work, "report.txt"), "w") as output:

        def report(line):
            print(line, flush=True)
            output.write(line + "\n")
            output.flush()

        for name, description in CANDIDATES.items():
            report(f"{name:<14}{description}")
        for group, number, flag in (("default", arguments.processes, ""),
                                    ("autotune0", arguments.controls, " --xla_gpu_autotune_level=0")):  # fmt: skip
            folders = []
            for index in range(number):
                folder = os.path.join(arguments.work, f"{group}_{index}")
                flags = environment.get("XLA_FLAGS", "") + flag
                if not cpu:
                    flags += f" --xla_gpu_dump_autotune_results_to={arguments.work}/autotune_{group}_{index}.txt"
                command = [sys.executable, os.path.abspath(__file__), "--child", folder, "--work", arguments.work,
                           "--time", str(arguments.time), "--interval", str(arguments.interval),
                           "--full", arguments.full]  # fmt: skip
                if arguments.state:
                    command += ["--state", os.path.abspath(arguments.state)]
                begin = time.perf_counter()
                with open(folder + ".log", "w") as log:
                    code = subprocess.call(
                        command, env={**environment, "XLA_FLAGS": flags.strip()}, stdout=log, stderr=subprocess.STDOUT
                    )
                report(f"[{group} {index}] exit {code}, {time.perf_counter() - begin:.0f} s")
                if code == 0:
                    folders.append(folder)
                failed |= code != 0
            if folders:
                report(f"\n==== {group}: {len(folders)} processes ====")
                _compare(folders, report)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
