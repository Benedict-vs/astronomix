"""
The emission helpers of the port (``astronomix/analysis_helpers/emission.py``, ``port/PORT_SPEC.md`` D11, task M4)
against the fork's main.

``golden/emission_main.npz`` holds every result of ``make_golden_emission.emission_results`` computed with the main
checkout in a separate process (the commit is recorded in it). Here the same evaluation runs with the port's library
and every array must equal the stored one bit for bit, with the same dtype: the module is a copy, its cooling
dependencies (``cooling_rate_cie_parabolic``, ``CIEParabolicParams``, ``_KI02GF12Model``) are the fork's, and the JAX
version is the same.

Bit for bit only on the CPU, where the references were made. On other hardware XLA rounds the transcendental
functions and the reductions differently; there a floating-point array must agree to ``OFF_CPU_ULPS`` units of
rounding of the precision its kernels ran in, relative to the largest value of the array (a luminosity or a profile
is a float64 sum of a map, so in the float32 cases it carries float32 rounding). Measured on one H200 (2026-12-22):
the maps differ by up to 38 units (the absorbed photon band, jitted: the emissivities are ``10**`` of interpolated
log10 tables, where a rounding of the exponent counts ln(10) times the exponent), everything else by up to 3.4 (the
luminosity of the same band); the bounds are 3.4 and 3.5 times that. Non-float arrays (names,
counts, masks) and the results computed on the host (tables, conversions) must be equal everywhere.
"""

# general
import os
import sys

# numerics
import numpy as np

# testing
import pytest

# jax
import jax

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from make_golden_emission import emission_results  # noqa: E402

GOLDEN_PATH = os.path.join(_HERE, "golden", "emission_main.npz")

#: Tolerance away from the CPU, in units of rounding of the array's dtype (see the module docstring).
OFF_CPU_ULPS = {"maps": 128, "other": 12}


def _difference(key, expected, actual):
    """
    What is wrong with ``actual``, or ``None``: bit for bit on the CPU; elsewhere the floats that JAX computed to
    ``OFF_CPU_ULPS`` of the largest value of the array, everything else exactly.

    The unit is the rounding of the precision the kernels ran in, the first part of the key, not of the array's
    dtype: a luminosity or a profile is a float64 sum (on the host) of a map in that precision.
    """
    precision = key.split("/")[0]
    computed_by_jax = precision in ("float32", "float64") and expected.dtype.kind == "f"
    if jax.default_backend() == "cpu" or not computed_by_jax:
        equal = np.array_equal(expected, actual, equal_nan=expected.dtype.kind == "f")
        return None if equal else "values differ"
    finite = np.isfinite(expected)
    if not np.array_equal(expected[~finite], actual[~finite], equal_nan=True) or not np.all(np.isfinite(actual[finite])):
        return "the non-finite values differ"
    if not finite.any():
        return None
    scale = float(np.max(np.abs(expected[finite])))
    difference = float(np.max(np.abs(actual[finite].astype(np.float64) - expected[finite].astype(np.float64))))
    unit = float(np.finfo(precision).eps) * scale
    allowed = OFF_CPU_ULPS["maps" if key.split("/")[1] == "maps" else "other"]
    if difference <= allowed * unit:
        return None
    return f"differs by {difference / unit:.1f} {precision} ulp of the largest value, {allowed} allowed"


@pytest.fixture(scope="module")
def golden():
    with np.load(GOLDEN_PATH) as data:
        return {key: data[key] for key in data.files}


@pytest.fixture(scope="module")
def port_results():
    from astronomix.analysis_helpers import emission

    return emission_results(emission)


def test_golden_records_the_main_commit(golden):
    assert len(str(golden["meta/commit"])) == 40
    assert str(golden["meta/library_path"]).endswith("astronomix")


def test_same_results(golden, port_results):
    stored = {key: value for key, value in golden.items() if not key.startswith("meta/")}
    assert sorted(port_results) == sorted(stored)
    mismatches = []
    for key in sorted(stored):
        expected, actual = stored[key], np.asarray(port_results[key])
        if expected.dtype != actual.dtype or expected.shape != actual.shape:
            mismatches.append(f"{key}: {actual.dtype}{actual.shape} != {expected.dtype}{expected.shape}")
        elif (difference := _difference(key, expected, actual)) is not None:
            mismatches.append(f"{key}: {difference}")
    assert not mismatches, f"{len(mismatches)} arrays:\n" + "\n".join(mismatches[:40])
