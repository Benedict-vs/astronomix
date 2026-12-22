"""
Measure how far ``pytests/port/test_positivity_shear_rule.py`` and ``test_native_pallas_dual_energy.py`` are from their
bounds on this backend, and how much of it is rounding.

The first run of the shear-rule tests on a GPU (one H200) failed in ``test_flag_off_equals_upstream`` for the strong
(1.3e-12) and the adversarial state (1.2e-7 of a component's largest flux, bound 1e-12). The golden results are from
the CPU. This script evaluates the tests' own cases and writes one JSON:

* ``fluxes``: every flux comparison with a golden file, per direction and variable, with the interface where the largest
  difference sits: its stencil, the scalings theta of the positivity limiter there, and the response of the same value
  to one unit in the last place of the input (``NUM_SEEDS`` random perturbations on this backend);
* ``amplification``: that response with parts of the scheme replaced (constant WENO weights, no limiter, first-order
  flux), which shows the operation that amplifies the rounding;
* ``runs``: the runs compared with a golden file, with their response to one unit in the last place;
* ``kernels``: the comparisons of the native flux with the Pallas kernels (both on this backend) of the two files.

    PYTHONPATH=<checkout>:<site with pytest> python port/gpu_diag/measure_shear_rule.py --out result.json

``test_sharded_restart.py`` needs no measurement: it compares runs of the same program bit for bit and has no golden.
"""

# general
import argparse
import json
import os
import subprocess
import sys
import time as clock

REPOSITORY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TESTS = os.path.join(REPOSITORY, "pytests", "port")
sys.path[:0] = [REPOSITORY, TESTS]

# numerics
import numpy as np  # noqa: E402

# jax
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

# the tests and the library
import _shear_rule_cases as cases  # noqa: E402
import test_native_pallas_dual_energy as dual_tests  # noqa: E402
import test_positivity_shear_rule as tests  # noqa: E402
from astronomix import time_integration  # noqa: E402
from astronomix._finite_difference._interface_fluxes import _weno, _weno_positivity  # noqa: E402

NUM_SEEDS = 12
VARIABLES = ("density", "momentum_x", "momentum_y", "momentum_z", "energy")

#: The golden comparisons of fluxes: ``label -> (state, flag, library of the golden file)``.
FLUX_COMPARISONS = {
    "flag_off_smooth": ("smooth", False, "upstream"),
    "flag_off_strong": ("strong", False, "upstream"),
    "flag_off_adversarial": ("adversarial", False, "upstream"),
    "flag_on_smooth": ("smooth", True, "main"),
}


def one_ulp_away(values, seed):
    """Every value moved by one unit in the last place, up or down at random; zeros stay."""
    up = np.random.default_rng(seed).random(values.shape) < 0.5
    moved = np.where(up, np.nextafter(values, np.inf), np.nextafter(values, -np.inf))
    return np.where(values == 0.0, 0.0, moved)


def fluxes_of(state, name, own_speed):
    """``test_positivity_shear_rule._fluxes`` for a given conserved state."""
    config, params, registered_variables, _ = tests._problem(cases.FLUX_STATES[name](), own_speed)
    return np.stack(
        [np.asarray(_weno._weno_flux(jnp.asarray(state), params, config, registered_variables, axis=a)) for a in range(3)]
    )


def flux_scale(fluxes):
    """The largest magnitude per direction and variable."""
    return np.max(np.abs(fluxes), axis=(2, 3, 4), keepdims=True)


def response_of_fluxes(name, own_speed, scale=None):
    """The largest change of every flux value over the perturbed inputs, relative to the scale."""
    state = cases.conserved(cases.FLUX_STATES[name]())
    fluxes = fluxes_of(state, name, own_speed)
    scale = flux_scale(fluxes) if scale is None else scale
    changes = [
        np.abs(fluxes_of(one_ulp_away(state, seed), name, own_speed) - fluxes) / scale for seed in range(NUM_SEEDS)
    ]
    return np.max(changes, axis=0), [float(np.max(change)) for change in changes]


def limiter_scalings(name, own_speed):
    """The four fractions of the limiter per direction (a separate, instrumented evaluation): the inflow state and the
    mirror of the plus and of the minus split flux, in the layout of the sweep (its axis first)."""
    recorded, original = [], _weno_positivity._admissible_fraction

    def recording(*arguments):
        fraction = original(*arguments)
        jax.debug.callback(lambda value: recorded.append(np.asarray(value)), fraction, ordered=True)
        return fraction

    _weno_positivity._admissible_fraction = recording
    jax.clear_caches()
    try:
        fluxes_of(cases.conserved(cases.FLUX_STATES[name]()), name, own_speed)
        jax.effects_barrier()
    finally:
        _weno_positivity._admissible_fraction = original
        jax.clear_caches()
    assert len(recorded) == 12
    scalings = []
    for axis in range(3):
        fractions = np.stack(recorded[4 * axis: 4 * axis + 4])
        expected = [cases.NUM_CELLS[axis]] + [n for index, n in enumerate(cases.NUM_CELLS) if index != axis]
        if list(fractions.shape[1:]) == expected:  # the active axis in front, the others in order
            fractions = np.moveaxis(fractions, 1, axis + 1)
        else:  # the active axis exchanged with the first one
            fractions = np.swapaxes(fractions, 1, axis + 1)
        assert fractions.shape[1:] == cases.NUM_CELLS
        scalings.append(fractions)
    return np.stack(scalings)


def stencil_of(name, axis, cell):
    """Density, velocity, pressure and Mach number of the six cells of an interface."""
    state = cases.conserved(cases.FLUX_STATES[name]())
    pressure = cases.pressure(state)
    rows = []
    for offset in range(-2, 4):
        index = list(cell)
        index[axis] = (index[axis] + offset) % state.shape[1 + axis]
        index = tuple(index)
        density = state[0][index]
        velocity = [float(state[1 + component][index] / density) for component in range(3)]
        sound_speed = float(np.sqrt(cases.GAMMA * pressure[index] / density))
        rows.append(
            dict(density=float(density), velocity=velocity, pressure=float(pressure[index]),
                 mach=float(np.linalg.norm(velocity) / sound_speed))
        )
    return rows


def measure_fluxes():
    result = {}
    for label, (name, own_speed, library) in FLUX_COMPARISONS.items():
        reference = tests._golden(library)[f"flux_{name}"]
        scale = flux_scale(reference)
        difference = np.abs(fluxes_of(cases.conserved(cases.FLUX_STATES[name]()), name, own_speed) - reference) / scale
        response, per_seed = response_of_fluxes(name, own_speed, scale)
        scalings = limiter_scalings(name, own_speed)
        theta = np.min(scalings, axis=1)
        axis, variable, *cell = (int(i) for i in np.unravel_index(int(np.argmax(difference)), difference.shape))
        per_component = lambda values: {  # noqa: E731
            f"flux_{'xyz'[a]}": dict(zip(VARIABLES, (float(v) for v in values[a].max(axis=(1, 2, 3))))) for a in range(3)
        }
        limited = np.broadcast_to(theta[:, None] < 1.0, difference.shape)
        result[label] = {
            "largest_difference": float(difference.max()),
            "largest_response": float(response.max()),
            "largest_response_per_seed": per_seed,
            "difference": per_component(difference),
            "response": per_component(response),
            "fraction_of_values_beyond_1e-12": {
                "difference": float(np.mean(difference > 1e-12)), "response": float(np.mean(response > 1e-12)),
            },
            "largest_difference_where_limiter": {
                "active": float(np.max(difference, where=limited, initial=0.0)),
                "inactive": float(np.max(difference, where=~limited, initial=0.0)),
            },
            # how many values differ by more than three times their own response (plus the rounding of the scale)
            "values_beyond_3_responses_and_1e-14": int(np.sum(difference > 3.0 * response + 1e-14)),
            "largest_of_those": float(np.max(difference, where=difference > 3.0 * response + 1e-14, initial=0.0)),
            "worst": {
                "direction": "xyz"[axis],
                "variable": VARIABLES[variable],
                "cell": cell,
                "response_there": float(response[(axis, variable, *cell)]),
                "largest_response_of_the_interface": float(response[(axis, slice(None), *cell)].max()),
                "theta_plus_inflow_mirror_minus_inflow_mirror": [float(v) for v in scalings[(axis, slice(None), *cell)]],
                "stencil": stencil_of(name, axis, cell),
            },
        }
        print(f"fluxes {label}: difference {difference.max():.2e}, one-ulp response {response.max():.2e}", flush=True)
    return result


def measure_amplification():
    """The one-ulp response with parts of the scheme replaced, relative to the scale of the full flux."""
    weights, fraction = _weno._weno_omega_weights_z, _weno_positivity._admissible_fraction

    def constant_weights(smoothness, *_):
        return jnp.full_like(smoothness, 0.1), jnp.full_like(smoothness, 0.3)

    def constant_fraction(value):
        return lambda base, *_: jnp.full_like(base[0], value)

    variants = {
        "full": (weights, fraction),
        "constant_weno_weights": (constant_weights, fraction),
        "limiter_off_theta_1": (weights, constant_fraction(1.0)),
        "constant_weno_weights_and_theta_1": (constant_weights, constant_fraction(1.0)),
        "first_order_theta_0": (weights, constant_fraction(0.0)),
    }
    result = {}
    for name in ("strong", "adversarial"):
        scale, result[name] = flux_scale(tests._golden("upstream")[f"flux_{name}"]), {}
        for variant, functions in variants.items():
            _weno._weno_omega_weights_z, _weno_positivity._admissible_fraction = functions
            jax.clear_caches()
            try:
                result[name][variant] = float(response_of_fluxes(name, False, scale)[0].max())
            finally:
                _weno._weno_omega_weights_z, _weno_positivity._admissible_fraction = weights, fraction
                jax.clear_caches()
    print("amplification", json.dumps(result), flush=True)
    return result


def measure_runs():
    result = {}
    comparisons = [(name, False, "upstream") for name in cases.RUNS]
    comparisons += [(name, True, "main") for name in cases.RUNS if name.startswith("smooth")]
    for name, own_speed, library in comparisons:
        golden = tests._golden(library)
        if f"run_{name}" not in golden:
            continue
        reference = golden[f"run_{name}"]
        state_name, boundary, dual_energy, fixed_timestep, end_time = cases.RUNS[name]

        def final_state(seed=None):
            config, params, registered_variables, state = tests._problem(
                cases.FLUX_STATES[state_name](), own_speed, boundary, dual_energy, fixed_timestep, end_time
            )
            if seed is not None:
                state = jnp.asarray(one_ulp_away(np.asarray(state), seed))
            return np.asarray(time_integration(state, config, params, registered_variables))

        final = final_state()
        label = f"{name}_flag_{'on' if own_speed else 'off'}"
        result[label] = {
            "difference": tests._relative_difference(final, reference),
            "response": max(tests._relative_difference(final_state(seed), final) for seed in range(NUM_SEEDS // 2)),
        }
        print("runs", label, " ".join(f"{key} {value:.2e}" for key, value in result[label].items()), flush=True)
    return result


def measure_kernels():
    result = {}
    for name in cases.FLUX_STATES:
        fields = cases.FLUX_STATES[name]()
        native, kernel = (tests._fluxes(fields, True, backend=b) for b in (tests._NATIVE, tests._PALLAS_INTERPRET))
        result[f"shear_{name}"] = {
            "difference": max(tests._relative_difference(*pair) for pair in zip(kernel, native)),
            "bound": tests.ROUNDING if name == "smooth" else tests.LIMITED_FLUX_ROUNDING,
        }
    for dimensionality, num_cells in dual_tests.GRIDS.items():
        for positivity_preserving in (True, False):
            for cold, ratio in ((0.0, 1.0), (dual_tests.COLD_FRACTION, 1.0), (dual_tests.COLD_FRACTION, 1.1)):
                difference, _ = dual_tests._flux_difference(num_cells, positivity_preserving, cold, ratio)
                label = f"dual_{dimensionality}d_{'pp' if positivity_preserving else 'plain'}_cold{cold}_ratio{ratio}"
                result[label] = {"difference": difference, "bound": dual_tests.ROUNDING}
    for label, entry in result.items():
        print("kernels", label, f"difference {entry['difference']:.2e} bound {entry['bound']:.0e}", flush=True)
    return result


SECTIONS = {
    "fluxes": measure_fluxes,
    "amplification": measure_amplification,
    "runs": measure_runs,
    "kernels": measure_kernels,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="the JSON file to write")
    parser.add_argument("--only", nargs="+", choices=list(SECTIONS), default=list(SECTIONS), help="sections to run")
    arguments = parser.parse_args()

    import astronomix

    commit = subprocess.run(["git", "-C", REPOSITORY, "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    results = {
        "meta": {
            "commit": commit.strip(),
            "library": os.path.dirname(os.path.abspath(astronomix.__file__)),
            "jax": jax.__version__,
            "backend": jax.default_backend(),
            "device": jax.devices()[0].device_kind,
        }
    }
    print(json.dumps(results["meta"]), flush=True)
    for name in arguments.only:
        start = clock.time()
        results[name] = SECTIONS[name]()
        print(f"{name}: {clock.time() - start:.0f} s", flush=True)
        with open(arguments.out, "w") as output:
            json.dump(results, output, indent=1)


if __name__ == "__main__":
    main()
