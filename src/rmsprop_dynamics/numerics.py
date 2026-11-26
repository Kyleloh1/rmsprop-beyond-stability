"""Small numerical utilities shared by all subpackages.

Conventions
-----------
Floating-point flags: NumPy's complex matrix product on macOS (Apple
Accelerate BLAS) can raise spurious divide/overflow/invalid flags on finite
data. Code that evaluates such products wraps them in ``fp_flags_silenced``
and then checks the result with ``require_finite``. A flag is therefore
never used as evidence; finiteness of the result is.

Arithmetic
----------
Not applicable (bookkeeping only).

Not claimed
-----------
Nothing here changes any computed value.
"""

import contextlib

import numpy as np

from .errors import require


@contextlib.contextmanager
def fp_flags_silenced():
    """Context manager that silences NumPy floating-point warnings.

    Inputs
    ------
    None.

    Outputs
    -------
    A context in which ``np.errstate(all='ignore')`` is active. Callers must
    check their results with ``require_finite`` afterwards.
    """
    with np.errstate(all="ignore"):
        yield


def require_finite(array, identifier, message):
    """Raise ``RmspropError(identifier, message)`` unless every entry is finite.

    Inputs
    ------
    array      : array-like of numbers
    identifier : namespaced error id, e.g. 'rmsprop_dynamics:circles:NonFinite'
    message    : explanation used in the error

    Outputs
    -------
    The input converted with ``np.asarray`` (for chaining).
    """
    values = np.asarray(array)
    require(np.all(np.isfinite(values)), identifier, message)
    return values
