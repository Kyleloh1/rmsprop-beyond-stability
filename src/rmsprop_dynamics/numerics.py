"""Small numerical utilities shared by all subpackages.

NumPy's complex matrix product on macOS (Apple Accelerate BLAS) can raise spurious
divide/overflow/invalid flags on finite data. Code that forms such products wraps them in
``fp_flags_silenced`` and then checks the result with ``require_finite``, so finiteness of the
result is tested, never a flag.
"""

import contextlib

import numpy as np

from .errors import require


@contextlib.contextmanager
def fp_flags_silenced():
    """Context manager that turns off NumPy's floating-point warnings inside its block.

    Check the result with ``require_finite`` afterwards.
    """
    with np.errstate(all="ignore"):
        yield


def require_finite(array, identifier, message):
    """Return ``array`` as a NumPy array after checking that every entry is finite.

    A NaN or infinite entry raises ``RmspropError(identifier, message)``.
    """
    values = np.asarray(array)
    require(np.all(np.isfinite(values)), identifier, message)
    return values
