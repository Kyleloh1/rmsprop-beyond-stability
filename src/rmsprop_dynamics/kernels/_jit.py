"""numba decorators and the no-FMA guard used by every compiled kernel.

All kernels are compiled with

    fastmath=False       IEEE semantics, no reassociation, no FMA contraction
    error_model='numpy'  division by zero gives inf/nan as in C instead of
                         raising ZeroDivisionError (e.g. W' = 0 in a Jacobian
                         entry, a zero column norm in QR, h = 0 in the
                         epsilon-inside sweep)
    cache=True           compiled code cached next to the source (__pycache__)
    nogil=True           kernels release the GIL (safe: they touch only arrays)

LLVM does not contract a*b+c into a fused multiply-add unless fastmath allows
it; ``fma_instructions`` lets the tests confirm that for each kernel on the
current platform.

Conventions
-----------
Kernels take every constant as an argument; the only intrinsic that fuses
is ``llvm_fma``, reserved for opt-in legacy-arithmetic kernels.

Arithmetic
----------
IEEE binary64 as compiled by LLVM with the options above.

Not claimed
-----------
Compilation settings only; correctness of each kernel is tested separately.
"""

import contextlib
import re

from llvmlite import ir
from numba import njit, prange  # noqa: F401  (re-exported for kernels)
from numba.core import types
from numba.extending import intrinsic

JIT_OPTIONS = dict(fastmath=False, error_model="numpy", cache=True, nogil=True)


@intrinsic
def llvm_fma(typingctx, a, b, c):
    """Fused multiply-add a*b + c with one rounding (LLVM ``llvm.fma.f64``).

    Inputs
    ------
    a, b, c : float64 (inside numba-compiled code only)

    Outputs
    -------
    float64 equal to the correctly rounded value of a*b + c.

    Used only by the opt-in legacy-arithmetic kernels that reproduce arrays
    produced by FMA-contracting compilers or libraries; the reference kernels
    never call it (see ``fma_instructions`` and tests).
    """
    signature = types.float64(types.float64, types.float64, types.float64)

    def codegen(context, builder, sig, args):
        function = builder.module.declare_intrinsic("llvm.fma", [ir.DoubleType()] * 3)
        return builder.call(function, list(args))

    return signature, codegen


@contextlib.contextmanager
def numba_threads(count):
    """Context manager that sets the numba thread count for parallel kernels.

    Inputs
    ------
    count : int; 0 or None keeps the current numba setting

    Outputs
    -------
    A context in which ``numba.get_num_threads() == count`` (restored on exit).
    """
    if not count:
        yield
        return
    import numba
    previous = numba.get_num_threads()
    numba.set_num_threads(int(count))
    try:
        yield
    finally:
        numba.set_num_threads(previous)


def jit(function=None, **overrides):
    """``numba.njit`` with the package's IEEE settings (see module docstring).

    Inputs
    ------
    function  : the Python function to compile (or None when used with arguments)
    overrides : numba options that replace the defaults (e.g. cache=False)

    Outputs
    -------
    numba dispatcher (or a decorator when ``function`` is None).
    """
    options = dict(JIT_OPTIONS, **overrides)
    if function is None:
        return lambda f: njit(**options)(f)
    return njit(**options)(function)


def jit_parallel(function=None, **overrides):
    """Like ``jit`` with ``parallel=True`` for kernels over independent lanes.

    Inputs
    ------
    function, overrides : as for ``jit``

    Outputs
    -------
    numba dispatcher compiled with parallel=True (use ``prange`` over lanes
    whose writes do not overlap).
    """
    return jit(function, parallel=True, **overrides)


_FMA = re.compile(r"\b(v?fn?m(add|sub)[a-z0-9.]*|fmla|fmls|vfmadd\w*|vfmsub\w*|vfnmadd\w*)\b")


def fma_instructions(dispatcher):
    """Return the fused multiply-add instructions found in a compiled kernel.

    Inputs
    ------
    dispatcher : a numba dispatcher that has been called at least once

    Outputs
    -------
    list of assembly lines containing FMA-type instructions (empty = none)
    """
    # numba refuses to inspect code loaded from its on-disk cache, so compile an
    # uncached copy with the same options and signatures and inspect that.
    options = {key: value for key, value in dispatcher.targetoptions.items() if key not in ("cache", "nopython")}
    fresh = njit(cache=False, **options)(dispatcher.py_func)
    lines = []
    for signature in dispatcher.signatures:
        fresh.compile(signature)
        assembly = fresh.inspect_asm(signature)
        lines.extend(line.strip() for line in assembly.splitlines() if _FMA.search(line))
    if not dispatcher.signatures:
        raise ValueError("call the kernel once before inspecting it")
    return lines
