"""Result objects shared by all solvers and kernels.

Every public solver returns a frozen dataclass derived from ``ResultBase``, whose arrays are made
read-only with ``freeze`` so that a caller cannot change a result in place.
"""

from dataclasses import dataclass, field

import numpy as np

STATE_ORDER = ("X1", "X2", "X3", "W1", "W2", "W3")
ADAM_STATE_ORDER = ("X1", "X2", "X3", "M1", "M2", "M3", "W1", "W2", "W3")
ARITHMETIC_BINARY64 = (
    "IEEE binary64, round to nearest; explicit left-to-right sums; no FMA")
MAP_CONVENTION = (
    "G(X,W): g=A X, W'=sqrt(beta W*W+(1-beta) g*g), X'=X-g/(W'+eps/h); P = G o G")


def freeze(array, dtype=float):
    """Return a C-contiguous read-only copy of ``array``; ``dtype=None`` keeps its dtype (labels, status codes)."""
    out = np.array(array, dtype=dtype, copy=True, order="C")
    out.setflags(write=False)
    return out


def freeze_complex(array):
    """Read-only complex128 copy of ``array``, e.g. Floquet multipliers."""
    return freeze(array, dtype=np.complex128)


@dataclass(frozen=True)
class HistoryEntry:
    """One entry of a solver history: the value of a named quantity at an iteration."""

    step: int
    quantity: str
    value: float
    note: str = ""


@dataclass(frozen=True)
class History:
    """Ordered, immutable tuple of ``HistoryEntry`` records."""

    entries: tuple = ()

    def append(self, step, quantity, value, note=""):
        """Return a new History with one more entry."""
        return History(self.entries + (HistoryEntry(int(step), str(quantity), float(value), str(note)),))

    def values(self, quantity):
        """Values recorded for ``quantity``, in order."""
        return [entry.value for entry in self.entries if entry.quantity == quantity]

    def as_list(self):
        """JSON-friendly list of dicts."""
        return [dict(step=e.step, quantity=e.quantity, value=e.value, note=e.note) for e in self.entries]


@dataclass(frozen=True)
class ResultBase:
    """Fields common to every result object."""

    schema: str  # versioned identifier 'rmsprop-<object>-v<N>'
    arithmetic: str = ARITHMETIC_BINARY64
    map_convention: str = MAP_CONVENTION
    state_order: tuple = STATE_ORDER  # names of the state coordinates in column order
    converged: object = None  # None for non-iterative computations
    residual: object = None  # final residual, in the norm of the producing function
    history: History = field(default_factory=History)
