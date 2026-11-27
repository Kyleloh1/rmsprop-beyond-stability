"""Verification checks recorded in every workflow receipt.

Each check compares a computed quantity with a reference and records the
comparison mode, the tolerance and the outcome. The reference is one of:
- a number printed in the paper;
- a saved value (in ``reference/printed_values/`` or ``inputs/frozen/``);
- a content hash of a saved array.

``reproduce.py verify`` aggregates the checks of all receipts into
docs/VERIFICATION_REPORT.md.

Modes
-----
config       an option equals the value stated in the caption or text
exact        deterministic, non-chaotic quantity; equality or tight tolerance
bitwise      content hash equals that of the frozen A_sym array
tolerance    |value - reference| <= atol + rtol |reference|
rounds_to    value, rounded to the printed digits, equals the printed number
bound        value lies inside [lower, upper]
statistical  chaotic or rounding-dependent quantity inside an explicit band
info         recorded for the report, not judged

Status
------
pass  the check holds.
fail  a decisive check does not hold; the workflow fails.
warn  a non-decisive check does not hold. This happens in two situations:
      (a) a comparison is decided by another, recorded check (for example a
          bitwise comparison with a saved array produced by FMA-contracting
          arithmetic, where a statistical check decides);
      (b) a documented discrepancy between the paper's wording and the
          computation. The note says which.
info  recorded only.

Conventions
-----------
Values are stored as given; arrays are converted to lists in receipts.

Arithmetic
----------
Comparisons in binary64. NaN never passes a check.

Not claimed
-----------
A passing check shows agreement with a reference; it is not a proof.
"""

from dataclasses import asdict, dataclass

import numpy as np

from .errors import require


@dataclass(frozen=True)
class Check:
    """One verification item.

    Fields
    ------
    key              short description of what is checked
    value            computed value (number, list, string or hash)
    reference        reference value
    reference_source where the reference comes from (paper line, saved file)
    mode             one of the modes in the module docstring
    tolerance        dict of tolerances or None
    status           'pass', 'fail', 'warn' or 'info'
    note             free text (why a check is non-decisive, etc.)
    """

    key: str
    value: object
    reference: object
    reference_source: str
    mode: str
    tolerance: object
    status: str
    note: str = ""

    def as_dict(self):
        """JSON-friendly dict of all fields (arrays and NumPy scalars converted)."""
        record = asdict(self)
        for name in ("value", "reference", "tolerance"):
            record[name] = _plain(record[name])
        return record


def _plain(value):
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
    """Check exact equality (lists compared elementwise).

    Inputs
    ------
    key, source, note : strings for the report
    value, reference  : numbers, strings or (nested) lists
    mode              : 'config' (default) or 'exact'

    Outputs
    -------
    Check with status 'pass' when ``value == reference``, else 'fail'.
    """
    equal = _plain(value) == _plain(reference)
    return Check(key, value, reference, source, mode, None, "pass" if equal else "fail", note)


def check_close(key, value, reference, source, atol=0.0, rtol=0.0, mode="tolerance", note=""):
    """Check ``|value - reference| <= atol + rtol |reference|`` elementwise.

    Inputs
    ------
    value, reference : numbers or arrays of the same shape (non-empty)
    atol, rtol       : absolute and relative tolerances (>= 0)
    mode             : 'tolerance' (default) or 'exact'

    Outputs
    -------
    Check; 'fail' if the shapes differ, an array is empty, any entry is NaN or
    any entry violates the bound.
    """
    value_array = np.asarray(value, dtype=float)
    reference_array = np.asarray(reference, dtype=float)
    ok = (value_array.shape == reference_array.shape and value_array.size > 0
          and bool(np.all(np.abs(value_array - reference_array) <= atol + rtol * np.abs(reference_array))))
    return Check(key, value, reference, source, mode, dict(atol=atol, rtol=rtol), "pass" if ok else "fail", note)


def rounds_to(value, printed):
    """Whether ``value`` rounded to the digits of ``printed`` equals ``printed``.

    Inputs
    ------
    value   : number
    printed : string as printed in the paper; scientific ('6.74e-3',
              '+6.086e-2'), fixed ('0.9991767') or percentage ('1.41%',
              compared with 100*value)

    Outputs
    -------
    bool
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
    """Check that ``value`` rounds to the number ``printed`` in the paper.

    Inputs
    ------
    value : number;  printed : string (see ``rounds_to``);  key, source, note : strings

    Outputs
    -------
    Check with mode 'rounds_to'.
    """
    ok = rounds_to(value, printed)
    return Check(key, value, printed, source, "rounds_to", None, "pass" if ok else "fail", note)


def check_bound(key, value, source, lower=None, upper=None, mode="bound", note=""):
    """Check ``lower <= value <= upper``.

    Inputs
    ------
    value        : number
    lower, upper : bounds; at least one must be given
    mode         : 'bound' (default) or another mode name

    Outputs
    -------
    Check; NaN always fails.
    """
    require(lower is not None or upper is not None, "rmsprop_dynamics:verification:NoBounds",
            f"check_bound({key!r}) needs a lower or an upper bound")
    v = float(value)
    ok = np.isfinite(v) and (lower is None or v >= lower) and (upper is None or v <= upper)
    return Check(key, value, dict(lower=lower, upper=upper), source, mode, None, "pass" if ok else "fail", note)


def check_bitwise(key, sha, reference_sha, source, decisive=True, note=""):
    """Compare two content hashes.

    Inputs
    ------
    sha, reference_sha : hex digests
    decisive           : False when another recorded check decides (the
                         failure is then a 'warn'; say which check in ``note``)

    Outputs
    -------
    Check with mode 'bitwise'.
    """
    if sha == reference_sha:
        status = "pass"
    else:
        status = "fail" if decisive else "warn"
    return Check(key, sha, reference_sha, source, "bitwise", None, status, note)


def check_band(key, value, reference, source, abs_band=None, rel_band=None, note=""):
    """Statistical check: ``|value - reference| <= abs_band + rel_band |reference|``.

    Inputs
    ------
    value, reference   : numbers
    abs_band, rel_band : band half-widths; at least one must be given. The band
                         must come from an independent source (reference file,
                         earlier run, analysis), never from the same run.

    Outputs
    -------
    Check with mode 'statistical'; NaN always fails.
    """
    require(abs_band is not None or rel_band is not None, "rmsprop_dynamics:verification:NoBand",
            f"check_band({key!r}) needs a band")
    tol = (abs_band or 0.0) + (rel_band or 0.0) * abs(float(reference))
    ok = bool(np.isfinite(float(value))) and abs(float(value) - float(reference)) <= tol
    return Check(key, value, reference, source, "statistical", dict(abs=abs_band, rel=rel_band),
                 "pass" if ok else "fail", note)


def check_true(key, condition, source, mode="exact", note=""):
    """Check that a boolean ``condition`` holds.

    Inputs
    ------
    condition : bool;  mode : 'exact' (default) or another mode name

    Outputs
    -------
    Check with value ``bool(condition)`` and reference True.
    """
    return Check(key, bool(condition), True, source, mode, None, "pass" if condition else "fail", note)


def info(key, value, note=""):
    """Record a value without judging it.

    Inputs
    ------
    key : string;  value : anything JSON-friendly;  note : string

    Outputs
    -------
    Check with mode and status 'info'.
    """
    return Check(key, value, None, "", "info", None, "info", note)
