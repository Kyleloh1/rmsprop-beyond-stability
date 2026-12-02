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
    """Return a read-only C-ordered copy of ``array``, converted to ``dtype``.

    ``dtype=None`` keeps the dtype of the input, for labels and status codes.
    """
    out = np.array(array, dtype=dtype, copy=True, order="C")
    out.setflags(write=False)
    return out


def freeze_complex(array):
    """Return a read-only complex128 copy of ``array``, for example of Floquet multipliers."""
    return freeze(array, dtype=np.complex128)


@dataclass(frozen=True)
class HistoryEntry:
    """One record of a solver: at iteration ``step`` the quantity named ``quantity`` had the value ``value``."""

    step: int
    quantity: str
    value: float
    note: str = ""


@dataclass(frozen=True)
class History:
    """The records of a solver run, an immutable tuple of ``HistoryEntry`` in the order they were made."""

    entries: tuple = ()

    def append(self, step, quantity, value, note=""):
        """Return a new ``History`` with one record added at the end; this one is unchanged."""
        return History(self.entries + (HistoryEntry(int(step), str(quantity), float(value), str(note)),))

    def values(self, quantity):
        """Return the list of values recorded under the name ``quantity``, in order."""
        return [entry.value for entry in self.entries if entry.quantity == quantity]

    def as_list(self):
        """Return the records as a list of dicts that can be written to JSON."""
        return [dict(step=e.step, quantity=e.quantity, value=e.value, note=e.note) for e in self.entries]


@dataclass(frozen=True)
class ResultBase:
    """Base class of every result object: which computation made it, with which arithmetic, and whether it converged."""

    schema: str  # versioned identifier 'rmsprop-<object>-v<N>'
    arithmetic: str = ARITHMETIC_BINARY64
    map_convention: str = MAP_CONVENTION
    state_order: tuple = STATE_ORDER  # names of the state coordinates in column order
    converged: object = None  # None for non-iterative computations
    residual: object = None  # final residual, in the norm of the producing function
    history: History = field(default_factory=History)
