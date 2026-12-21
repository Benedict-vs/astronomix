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
rounding of its dtype, relative to each value and to the largest value of the array. Not measured on a GPU; chosen
from the conditioning: the emissivities are ``10**`` of interpolated log10 tables (|log10| up to ~25, so a rounding of
the exponent gives ln(10) * 25 ~ 60 ulp relative), and the maps are sums of these along a line of sight of at most
64 cells (up to 64 ulp of the largest term); 256 ulp covers both with a margin of about two. Non-float arrays (names,
counts, masks) must be equal everywhere.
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
OFF_CPU_ULPS = 256


def _equal(expected, actual):
    """Bit for bit on the CPU; elsewhere floats to ``OFF_CPU_ULPS``, everything else exactly."""
    floating = expected.dtype.kind in "fc"
    if jax.default_backend() == "cpu" or not floating:
        return np.array_equal(expected, actual, equal_nan=floating)
    tolerance = OFF_CPU_ULPS * np.finfo(expected.dtype).eps
    finite = np.isfinite(expected)
    scale = np.max(np.abs(expected[finite])) if finite.any() else 0.0
    return bool(
        np.array_equal(np.isnan(expected), np.isnan(actual))
        and np.array_equal(expected[~finite & ~np.isnan(expected)], actual[~finite & ~np.isnan(expected)])
        and np.allclose(actual[finite], expected[finite], rtol=tolerance, atol=tolerance * scale)
    )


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
        elif not _equal(expected, actual):
            mismatches.append(f"{key}: values differ")
    assert not mismatches, "\n".join(mismatches[:40])
