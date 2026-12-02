"""Verification checks recorded in every script receipt.

A check compares a computed quantity with a number printed in the paper, a saved value (in
``reference/printed_values/`` or ``inputs/saved/``) or a content hash of a saved array, and
records the mode, the tolerance and the outcome. ``reproduce.py verify`` collects the checks of
all receipts into docs/VERIFICATION_REPORT.md.

Modes:
    config       an option equals the value stated in the caption or text
    exact        a deterministic, non-chaotic quantity, equal or within a tight tolerance
    bitwise      a content hash equals that of the saved array
    tolerance    |value - reference| <= atol + rtol |reference|
    rounds_to    the value rounded to the printed digits equals the printed number
    bound        the value lies in [lower, upper]
    statistical  a chaotic or rounding-dependent quantity lies in an explicit band
    info         recorded for the report, not judged
Status 'fail' means a decisive check does not hold and the script fails. 'warn' means a
non-decisive check does not hold, either because another recorded check decides (for example a
bitwise comparison with an array saved by FMA-contracting arithmetic, decided by a statistical
check) or because of a documented discrepancy between the paper's wording and the computation;
the note says which. Comparisons are in binary64 and NaN never passes.

The saved hashes were made on macOS arm64 (REFERENCE_PLATFORM). Elsewhere the system math library
can change the last bits of a result, so there a hash mismatch is a 'warn' and the other checks decide.
"""

import platform
from dataclasses import asdict, dataclass

import numpy as np

from .errors import require

REFERENCE_PLATFORM = ("Darwin", "arm64")  # (platform.system(), platform.machine()) of the saved hashes


@dataclass(frozen=True)
class Check:
    """One comparison made by a script and its outcome; ``mode`` is a mode listed at the top of this module."""

    key: str
    value: object
    reference: object
    reference_source: str  # where the reference comes from (paper line, saved file)
    mode: str
    tolerance: object  # dict of tolerances or None
    status: str  # 'pass', 'fail', 'warn' or 'info'
    note: str = ""  # free text, e.g. why a check is non-decisive

    def as_dict(self):
        """Return all fields as a dict for JSON, with arrays and NumPy scalars in the compared values converted."""
        record = asdict(self)
        for name in ("value", "reference", "tolerance"):
            record[name] = _plain(record[name])
        return record


def _plain(value):
    """Return ``value`` with arrays as lists and NumPy numbers as Python numbers, also inside lists and tuples."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def check_equal(key, value, reference, source, mode="config", note=""):
    """Return a ``Check`` that ``value`` equals ``reference`` exactly, lists elementwise.

    ``mode`` is 'config' for an option or 'exact' for a computed value.
    """
    equal = _plain(value) == _plain(reference)
    return Check(key, value, reference, source, mode, None, "pass" if equal else "fail", note)


def check_close(key, value, reference, source, atol=0.0, rtol=0.0, mode="tolerance", note=""):
    """Return a ``Check`` that ``|value - reference| <= atol + rtol |reference|`` for every entry.

    It fails if the shapes differ, an array is empty, or an entry is NaN or violates the bound.
    """
    value_array = np.asarray(value, dtype=float)
    reference_array = np.asarray(reference, dtype=float)
    ok = (value_array.shape == reference_array.shape and value_array.size > 0
          and bool(np.all(np.abs(value_array - reference_array) <= atol + rtol * np.abs(reference_array))))
    return Check(key, value, reference, source, mode, dict(atol=atol, rtol=rtol), "pass" if ok else "fail", note)


def rounds_to(value, printed):
    """Return whether ``value``, rounded to the digits of the string ``printed``, equals the printed number.

    ``printed`` may be scientific ('6.74e-3', '+6.086e-2'), fixed ('0.9991767') or a percentage
    ('1.41%', compared with 100 value). A value that is not finite gives False.
    """
    text = printed.strip().replace("−", "-")
    if text.endswith("%"):
        text = text[:-1]
        value = 100.0 * float(value)
    if not np.isfinite(float(value)):
        return False
    if "e" in text.lower():
        mantissa = text.lower().split("e")[0]
        digits = len(mantissa.split(".")[1]) if "." in mantissa else 0
        return float(f"{float(value):.{digits}e}") == float(text)
    digits = len(text.split(".")[1]) if "." in text else 0
    return float(f"{float(value):.{digits}f}") == float(text)


def check_rounds_to(key, value, printed, source, note=""):
    """Return a ``Check`` that ``value`` rounds to the number ``printed`` in the paper (see ``rounds_to``)."""
    ok = rounds_to(value, printed)
    return Check(key, value, printed, source, "rounds_to", None, "pass" if ok else "fail", note)


def check_bound(key, value, source, lower=None, upper=None, mode="bound", note=""):
    """Return a ``Check`` that ``lower <= value <= upper``; at least one bound must be given, and NaN fails."""
    require(lower is not None or upper is not None, "rmsprop_dynamics:verification:NoBounds",
            f"check_bound({key!r}) needs a lower or an upper bound")
    v = float(value)
    ok = np.isfinite(v) and (lower is None or v >= lower) and (upper is None or v <= upper)
    return Check(key, value, dict(lower=lower, upper=upper), source, mode, None, "pass" if ok else "fail", note)


def check_bitwise(key, sha, reference_sha, source, decisive=True, note=""):
    """Return a ``Check`` that the content hash ``sha`` equals ``reference_sha``.

    With ``decisive=False``, or on a platform other than REFERENCE_PLATFORM, a mismatch is a 'warn'
    instead of a 'fail'; say in ``note`` which check decides.
    """
    here = (platform.system(), platform.machine())
    if sha == reference_sha:
        status = "pass"
    elif decisive and here == REFERENCE_PLATFORM:
        status = "fail"
    else:
        status = "warn"
        if here != REFERENCE_PLATFORM:
            note = (f"{note}; " if note else "") + (f"hash saved on {REFERENCE_PLATFORM[0]} {REFERENCE_PLATFORM[1]},"
                                                    f" run on {here[0]} {here[1]}")
    return Check(key, sha, reference_sha, source, "bitwise", None, status, note)


def check_band(key, value, reference, source, abs_band=None, rel_band=None, note=""):
    """Return a ``Check`` that ``|value - reference| <= abs_band + rel_band |reference|``, of mode 'statistical'.

    At least one band must be given, and NaN fails. The band must come from an independent source
    (a saved file, a separate computation, analysis), never from the same run.
    """
    require(abs_band is not None or rel_band is not None, "rmsprop_dynamics:verification:NoBand",
            f"check_band({key!r}) needs a band")
    tol = (abs_band or 0.0) + (rel_band or 0.0) * abs(float(reference))
    ok = bool(np.isfinite(float(value))) and abs(float(value) - float(reference)) <= tol
    return Check(key, value, reference, source, "statistical", dict(abs=abs_band, rel=rel_band),
                 "pass" if ok else "fail", note)


def check_true(key, condition, source, mode="exact", note=""):
    """Return a ``Check`` that passes if ``condition`` is true."""
    return Check(key, bool(condition), True, source, mode, None, "pass" if condition else "fail", note)


def info(key, value, note=""):
    """Return a ``Check`` that records a value without judging it."""
    return Check(key, value, None, "", "info", None, "info", note)
