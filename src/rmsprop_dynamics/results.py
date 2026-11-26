"""Structured result objects shared by all solvers and kernels.

Every public solver returns a frozen dataclass that derives from
``ResultBase``. This mirrors the MATLAB result structs in the codes of J. D. Mireles-James, which
carry ``schema``, ``arithmetic``, ``mapConvention`` and ``stateOrder`` fields
plus a separate ``history`` struct. Arrays stored in results are made
read-only with ``freeze`` so a caller cannot silently mutate a result.
"""

from dataclasses import dataclass, field

import numpy as np

STATE_ORDER = ("X1", "X2", "X3", "W1", "W2", "W3")
ADAM_STATE_ORDER = ("X1", "X2", "X3", "M1", "M2", "M3", "W1", "W2", "W3")
ARITHMETIC_BINARY64 = (
    "IEEE binary64, round to nearest; explicit left-to-right sums; no FMA; "
    "floating-point evaluation only (no interval enclosure)")
MAP_CONVENTION = (
    "G(X,W): g=A X, W'=sqrt(beta W*W+(1-beta) g*g), X'=X-g/(W'+eps/h); "
    "code name F == paper name G; P = G o G")


def freeze(array, dtype=float):
    """Return a C-contiguous read-only copy of ``array``.

    Inputs
    ------
    array : array-like
    dtype : target dtype (default float64); ``None`` keeps the input dtype
            (use it for integer labels, status codes and complex values)

    Outputs
    -------
    numpy.ndarray with ``flags.writeable == False``.
    """
    out = np.array(array, dtype=dtype, copy=True, order="C")
    out.setflags(write=False)
    return out


def freeze_complex(array):
    """Read-only complex128 copy of ``array`` (e.g. Floquet multipliers).

    Inputs
    ------
    array : array-like of numbers

    Outputs
    -------
    numpy.ndarray of dtype complex128 with ``flags.writeable == False``.
    """
    return freeze(array, dtype=np.complex128)


@dataclass(frozen=True)
class HistoryEntry:
    """One entry of a solver history.

    Fields
    ------
    step     iteration number
    quantity name of the recorded quantity (e.g. 'residual')
    value    its value
    note     free text
    """

    step: int
    quantity: str
    value: float
    note: str = ""


@dataclass(frozen=True)
class History:
    """Ordered, immutable list of ``HistoryEntry`` records.

    Fields
    ------
    entries  tuple of HistoryEntry
    """

    entries: tuple = ()

    def append(self, step, quantity, value, note=""):
        """Return a new History with one more entry (the History itself is immutable)."""
        return History(self.entries + (HistoryEntry(int(step), str(quantity), float(value), str(note)),))

    def values(self, quantity):
        """Return the values recorded for ``quantity`` in order."""
        return [entry.value for entry in self.entries if entry.quantity == quantity]

    def as_list(self):
        """JSON-friendly list of dicts."""
        return [dict(step=e.step, quantity=e.quantity, value=e.value, note=e.note) for e in self.entries]


@dataclass(frozen=True)
class ResultBase:
    """Common fields of every result object.

    Fields
    ------
    schema : str
        Versioned identifier ``'rmsprop-<object>-v<N>'``.
    arithmetic : str
        Statement of the arithmetic used (see ``ARITHMETIC_BINARY64``).
    map_convention : str
        Statement of the map convention (see ``MAP_CONVENTION``).
    state_order : tuple of str
        Names of the state coordinates in column order.
    converged : bool or None
        Solver convergence flag (``None`` for non-iterative computations).
    residual : float or None
        Final residual in the norm stated by the producing function.
    history : History
        Per-iteration diagnostics.
    """

    schema: str
    arithmetic: str = ARITHMETIC_BINARY64
    map_convention: str = MAP_CONVENTION
    state_order: tuple = STATE_ORDER
    converged: object = None
    residual: object = None
    history: History = field(default_factory=History)
