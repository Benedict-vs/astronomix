"""
The emission helpers of the port (``astronomix/analysis_helpers/emission.py``, ``port/PORT_SPEC.md`` D11, task M4)
against the fork's main.

``golden/emission_main.npz`` holds every result of ``make_golden_emission.emission_results`` computed with the main
checkout in a separate process (the commit is recorded in it). Here the same evaluation runs with the port's library
and every array must equal the stored one bit for bit, with the same dtype: the module is a copy, its cooling
dependencies (``cooling_rate_cie_parabolic``, ``CIEParabolicParams``, ``_KI02GF12Model``) are the fork's, and the JAX
version is the same.
"""

# general
import os
import sys

# numerics
import numpy as np

# testing
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from make_golden_emission import emission_results  # noqa: E402

GOLDEN_PATH = os.path.join(_HERE, "golden", "emission_main.npz")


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
        elif not np.array_equal(expected, actual, equal_nan=expected.dtype.kind in "fc"):
            mismatches.append(f"{key}: values differ")
    assert not mismatches, "\n".join(mismatches[:40])
