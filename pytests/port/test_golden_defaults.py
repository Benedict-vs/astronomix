"""
Default configurations are unchanged by the port (``port/PORT_SPEC.md``, principle 2).

Reruns the small default-configuration runs of ``_golden_cases.py`` (1D finite-difference hydro with and without
step retries, 2D finite-difference MHD, 3D VL2) and compares their final states with the ones stored from upstream
``4e18d3a`` by ``make_golden_defaults.py``.

    JAX_PLATFORMS=cpu python -m pytest pytests/port/test_golden_defaults.py
"""

# general
import os
import sys

# testing
import pytest

# numerics
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from _golden_cases import CASES  # noqa: E402

GOLDEN_PATH = os.path.join(_HERE, "golden", "default_runs.npz")

pytestmark = pytest.mark.x64


@pytest.mark.parametrize("name", sorted(CASES))
def test_default_run_unchanged(name):
    """The final state of the case equals the stored upstream state to rounding (rtol 1e-13)."""
    with np.load(GOLDEN_PATH) as golden:
        reference = golden[name]
    final = CASES[name]()
    assert final.shape == reference.shape
    np.testing.assert_allclose(final, reference, rtol=1e-13, atol=0.0)
