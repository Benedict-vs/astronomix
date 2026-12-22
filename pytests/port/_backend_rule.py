"""
The comparison rule of the tests that hold a result to a stored or recomputed reference bit for bit.

The references were made on the CPU, and two differently compiled programs of the same arithmetic round alike there.
On a GPU neither holds: XLA fuses other operations together, contracts multiply-adds and has its own exponentials,
so the same comparison is one to rounding. ``assert_bitwise_on_cpu`` is that rule: bit for bit when JAX's platform is
the CPU, elsewhere within a bound that the caller states and explains, with the measured difference in the message.
"""

# jax
import jax

# numerics
import numpy as np


def on_cpu():
    """Whether the comparison is bit for bit (JAX's platform is the CPU)."""
    return jax.default_backend() == "cpu"


def largest_per_variable(reference):
    """The largest magnitude of every variable (first axis) of a state-shaped array, broadcastable to it."""
    reference = np.asarray(reference)
    return np.max(np.abs(reference), axis=tuple(range(1, reference.ndim)), keepdims=True)


def assert_bitwise_on_cpu(value, reference, allowed, label=""):
    """
    ``value`` equals ``reference`` bit for bit on the CPU; elsewhere as ``assert_within`` with the bound ``allowed``.
    """
    if on_cpu():
        value, reference = np.asarray(value), np.asarray(reference)
        assert value.dtype == reference.dtype, f"{label}: {value.dtype} against {reference.dtype}"
        assert value.shape == reference.shape, f"{label}: {value.shape} against {reference.shape}"
        np.testing.assert_array_equal(value, reference, err_msg=label)
        return
    assert_within(value, reference, allowed, label)


def assert_within(value, reference, allowed, label=""):
    """
    ``|value - reference| <= allowed`` everywhere.

    Args:
        value: The result.
        reference: The reference, of the same shape and dtype.
        allowed: The largest absolute difference, broadcastable to the arrays. Entries that are equal (also
            infinities) always pass; a NaN never does unless both are NaN.
        label: The name of the comparison for the message.
    """
    value, reference = np.asarray(value), np.asarray(reference)
    assert value.shape == reference.shape and value.dtype == reference.dtype, (
        f"{label}: {value.dtype}{value.shape} against {reference.dtype}{reference.shape}"
    )
    allowed = np.broadcast_to(np.asarray(allowed, np.float64), reference.shape)
    equal = (value == reference) | (np.isnan(value) & np.isnan(reference))
    with np.errstate(invalid="ignore"):
        difference = np.where(equal, 0.0, np.abs(value.astype(np.float64) - reference.astype(np.float64)))
    outside = ~(difference <= allowed)  # also catches a NaN difference
    if not outside.any():
        return
    with np.errstate(divide="ignore", invalid="ignore"):
        excess = np.nan_to_num(np.where(outside, difference / allowed, 0.0), nan=np.inf)
    worst = np.unravel_index(int(np.argmax(excess)), excess.shape)
    raise AssertionError(
        f"{label}: {int(outside.sum())} of {outside.size} values differ by more than the bound; the largest "
        f"difference is {float(np.nanmax(difference)):.3e}; the worst value {[int(i) for i in worst]} is "
        f"{value[worst]!r}, the reference {reference[worst]!r}: {float(difference[worst]):.3e}, "
        f"{float(excess[worst]):.2f} times the bound {float(allowed[worst]):.3e}"
    )
