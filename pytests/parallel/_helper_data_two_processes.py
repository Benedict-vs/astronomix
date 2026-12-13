"""
The sharded helper-data build (``get_helper_data`` with a sharding, port task C4c) on several processes.

Builds the padded helper data of a small 3D grid (all fields; ``r``; the 1D axes; ``r`` and the axes) on a mesh of
two devices, split along x and along z, in float32. Checks (one PASS/FAIL line each, process 0 prints): every process
holds only the shards of its own devices; the fields gathered from all processes equal

* the reference built in one process on the same mesh layout (``--reference``, written by
  ``test_helper_data_two_processes.py``), bit for bit;
* the eager build (no sharding) of this process: bit for bit for the 1D axes and the centres, to 8 ulp for ``r``;

that every field lives on the whole mesh (not fully addressable on one process) with the expected sharding, and that
one multi-process jit reads the helper data together with a sharded state and gives the eager result.

One of N processes (one CPU device each, gloo collectives); see ``run_helper_data_2proc.sh``::

    python pytests/parallel/_helper_data_two_processes.py --reference REF.npz --coordinator localhost:PORT \
        --num-processes 2 --process-id I

Exit code 1 if any check fails.
"""

# general
import argparse
import os
import sys


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, help="npz of the single-process build (build_all)")
    parser.add_argument("--coordinator", default=None, help="host:port of the coordinator (multi-process mode)")
    parser.add_argument("--num-processes", type=int, default=1)
    parser.add_argument("--process-id", type=int, default=0)
    return parser.parse_args(argv)


if __name__ == "__main__":
    ARGUMENTS = parse_arguments()
    # one CPU device per process (replacing a count inherited from the environment, e.g. from a pytest process)
    flags = [f for f in os.environ.get("XLA_FLAGS", "").split() if "xla_force_host_platform_device_count" not in f]
    os.environ["XLA_FLAGS"] = " ".join(flags + ["--xla_force_host_platform_device_count=1"])

# numerics
import numpy as np

# jax (astronomix is imported inside the functions: in the multi-process mode jax.distributed.initialize must come
# first)
import jax
from jax.experimental import multihost_utils
from jax.sharding import AxisType, NamedSharding, PartitionSpec

#: Mesh axis names of the state (variable, x, y, z).
AXES = ("variable", "x", "y", "z")

#: name -> mesh layout of two devices
LAYOUTS = {"x split": (1, 2, 1, 1), "z split": (1, 1, 1, 2)}

#: The largest difference of ``r`` between the sharded and the eager build, in units in the last place.
MAX_ULP_R = 8


def grid_config():
    """A 3D grid of unequal sides with 4 ghost cells (padded 24 x 24 x 40)."""
    from astronomix import SimulationConfig
    from astronomix.option_classes.simulation_config import StaticFloatVector, StaticIntVector

    return SimulationConfig(
        dimensionality=3,
        num_cells=StaticIntVector(16, 16, 32),
        box_size=StaticFloatVector(1.0, 1.0, 2.0),
        num_ghost_cells=4,
    )


def requirement_sets():
    from astronomix.data_classes.simulation_helper_data import _ALL_FIELDS_REQUIRED, HelperDataRequirements

    axes = dict(needs_cell_centers_x=True, needs_cell_centers_y=True, needs_cell_centers_z=True)
    return {
        "all fields": _ALL_FIELDS_REQUIRED,
        "r only": HelperDataRequirements(needs_r=True),
        "axes only": HelperDataRequirements(**axes),
        "r + axes": HelperDataRequirements(needs_r=True, **axes),
    }


#: The fields split like the state (the others are replicated).
SPATIAL_FIELDS = ("r", "geometric_centers", "volumetric_centers")


def expected_sharding(name, ndim, sharding):
    """The sharding a field must carry: the state's spatial entries for the 3D fields, replicated otherwise."""
    spatial = tuple(sharding.spec[1:4])
    if name not in SPATIAL_FIELDS:
        return NamedSharding(sharding.mesh, PartitionSpec())
    return NamedSharding(sharding.mesh, PartitionSpec(*spatial, *([None] * (ndim - 3))))


#: The number of variables of the test state consumed together with the helper data.
NUM_STATE_VARIABLES = 2


def consume(state, helper_data):
    """A program that reads every built field together with the state (shape (vars, X, Y, Z))."""
    import jax.numpy as jnp

    out = state
    if helper_data.r is not None:
        out = out * helper_data.r
    if helper_data.cell_centers_x is not None:
        out = (
            out
            + helper_data.cell_centers_x[None, :, None, None]
            + helper_data.cell_centers_y[None, None, :, None]
            + helper_data.cell_centers_z[None, None, None, :]
        )
    for centres in (helper_data.geometric_centers, helper_data.volumetric_centers):
        if centres is not None:
            out = out + jnp.sum(centres, axis=-1)
    return out


def state_sharding(layout, devices):
    mesh = jax.make_mesh(layout, AXES, axis_types=(AxisType.Auto,) * 4, devices=devices)
    return NamedSharding(mesh, PartitionSpec(*AXES))


def build(layout, requirements, devices):
    """The padded helper data built with the state sharding of ``layout`` over ``devices``."""
    from astronomix import get_helper_data

    return get_helper_data(grid_config(), state_sharding(layout, devices), padded=True, requirements=requirements)


def build_all(devices):
    """Every field of every case, gathered to numpy: key ``layout/requirements/field``."""
    fields = {}
    for layout_name, layout in LAYOUTS.items():
        for requirements_name, requirements in requirement_sets().items():
            helper_data = build(layout, requirements, devices)
            for name, value in helper_data._asdict().items():
                if value is not None:
                    fields[f"{layout_name}/{requirements_name}/{name}"] = gather(value)
    return fields


def gather(array):
    """The global value of a (possibly sharded, possibly multi-process) array on every process."""
    if array.is_fully_addressable:
        return np.asarray(array)
    return np.asarray(multihost_utils.process_allgather(array, tiled=True))


def checks_against(reference_path):
    from astronomix import get_helper_data

    checks = []

    def check(name, passed, detail=""):
        checks.append((name, bool(passed), detail))

    devices = jax.devices()
    with np.load(reference_path) as reference_file:
        reference = {key: reference_file[key] for key in reference_file.files}
    for layout_name, layout in LAYOUTS.items():
        for requirements_name, requirements in requirement_sets().items():
            case = f"{layout_name}/{requirements_name}"
            sharding = state_sharding(layout, devices)
            sharded = build(layout, requirements, devices)
            eager = get_helper_data(grid_config(), padded=True, requirements=requirements)
            for name, value in sharded._asdict().items():
                if value is None:
                    check(f"{case}/{name} not built", getattr(eager, name) is None)
                    continue
                # a field committed to one local device (or one process) could not be consumed by a
                # multi-process jit; every field must live on the whole mesh
                check(
                    f"{case}/{name}: placed on the global mesh (not fully addressable)",
                    jax.process_count() == 1 or not value.is_fully_addressable,
                )
                check(
                    f"{case}/{name}: sharding",
                    value.sharding.is_equivalent_to(expected_sharding(name, value.ndim, sharding), value.ndim),
                    str(value.sharding),
                )
                if name in SPATIAL_FIELDS:
                    check(
                        f"{case}/{name}: each shard smaller than the field",
                        all(shard.data.size < value.size for shard in value.addressable_shards),
                    )
                own_devices = {shard.device for shard in value.addressable_shards}
                check(
                    f"{case}/{name}: shards only on this process's devices",
                    own_devices == set(jax.local_devices()),
                    f"{sorted(map(str, own_devices))}",
                )
                for shard in value.addressable_shards:
                    expected = np.asarray(getattr(eager, name))[shard.index]
                    data = np.asarray(shard.data)
                    if name == "r":
                        ulp = float(np.max(np.abs(data - expected) / np.spacing(np.abs(expected))))
                        check(f"{case}/{name}: own shard {shard.index} vs eager", ulp <= MAX_ULP_R, f"{ulp} ulp")
                    else:
                        check(f"{case}/{name}: own shard {shard.index} vs eager", np.array_equal(data, expected))
                gathered = gather(value)
                key = f"{case}/{name}"
                check(
                    f"{key}: gathered equals the single-process build bit for bit",
                    key in reference and np.array_equal(gathered, reference[key]),
                )
                expected = np.asarray(getattr(eager, name))
                if name == "r":
                    ulp = float(np.max(np.abs(gathered - expected) / np.spacing(np.abs(expected))))
                    check(f"{key}: gathered vs eager", ulp <= MAX_ULP_R, f"{ulp} ulp")
                else:
                    check(f"{key}: gathered equals eager", np.array_equal(gathered, expected))

            # one multi-process jit that reads the helper data together with a sharded state
            import jax.numpy as jnp

            shape = (NUM_STATE_VARIABLES,) + sharded.r.shape if sharded.r is not None else None
            if shape is None:
                shape = (NUM_STATE_VARIABLES,) + tuple(
                    axis.shape[0] for axis in (sharded.cell_centers_x, sharded.cell_centers_y, sharded.cell_centers_z)
                )
            state = jax.jit(lambda: jnp.ones(shape, jnp.float32), out_shardings=sharding)()
            try:
                result = jax.jit(consume, out_shardings=sharding)(state, sharded)
                gathered = gather(result)
                expected = np.asarray(consume(np.ones(shape, np.float32), eager))
                check(
                    f"{case}: consumed with a sharded state in one jit",
                    np.allclose(gathered, expected, rtol=1e-6, atol=1e-6),
                    f"max abs {float(np.max(np.abs(gathered - expected)))}",
                )
            except Exception as error:  # reported as a failed check
                check(f"{case}: consumed with a sharded state in one jit", False, f"{type(error).__name__}: {error}")
    return checks


def report(checks, header):
    """Print one line per check (process 0 only); True if every check passed."""
    failed = [name for name, passed, _ in checks if not passed]
    if jax.process_index() == 0:
        print(header, flush=True)
        for name, passed, detail in checks:
            print(f"{'PASS' if passed else 'FAIL'}: {name}" + (f" -- {detail}" if detail else ""), flush=True)
        print(f"{'FAIL' if failed else 'PASS'}: all checks ({len(failed)} failed of {len(checks)})", flush=True)
    elif failed:
        print("FAIL on process", jax.process_index(), failed, flush=True)
    return not failed


def main(arguments):
    if arguments.coordinator:
        jax.config.update("jax_cpu_collectives_implementation", "gloo")
        jax.distributed.initialize(
            arguments.coordinator, num_processes=arguments.num_processes, process_id=arguments.process_id
        )
    import astronomix

    header = (
        f"helper data two processes: astronomix from {os.path.dirname(astronomix.__file__)}; "
        f"{jax.process_count()} process(es), {jax.device_count()} devices, jax {jax.__version__}"
    )
    passed = report(checks_against(arguments.reference), header)
    if arguments.coordinator:
        jax.distributed.shutdown()
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main(ARGUMENTS))
