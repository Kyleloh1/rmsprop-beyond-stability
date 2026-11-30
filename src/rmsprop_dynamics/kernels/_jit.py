"""numba decorators and the FMA check used by every compiled kernel.

Kernels compile with fastmath=False (IEEE semantics, no reassociation, no FMA
contraction), error_model='numpy' (division by zero gives inf/nan instead of
raising), cache=True and nogil=True. Kernels take every constant as an
argument; the only intrinsic that fuses is ``llvm_fma``, reserved for the
opt-in kernels with fused multiply-adds (fp_contract='fma').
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
    """Fused multiply-add a*b + c with one rounding (LLVM ``llvm.fma.f64``), for compiled code only.

    Only the kernels with fused multiply-adds call it, to reproduce arrays made by
    FMA-contracting compilers; the reference kernels never do.
    """
    signature = types.float64(types.float64, types.float64, types.float64)

    def codegen(context, builder, sig, args):
        function = builder.module.declare_intrinsic("llvm.fma", [ir.DoubleType()] * 3)
        return builder.call(function, list(args))

    return signature, codegen


@contextlib.contextmanager
def numba_threads(count):
    """Context manager that sets the numba thread count; 0 or None keeps the current setting."""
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
    """``numba.njit`` with the package's IEEE settings; ``overrides`` replace the defaults."""
    options = dict(JIT_OPTIONS, **overrides)
    if function is None:
        return lambda f: njit(**options)(f)
    return njit(**options)(function)


def jit_parallel(function=None, **overrides):
    """Like ``jit`` with ``parallel=True``, for ``prange`` loops over lanes whose writes do not overlap."""
    return jit(function, parallel=True, **overrides)


_FMA = re.compile(r"\b(v?fn?m(add|sub)[a-z0-9.]*|fmla|fmls|vfmadd\w*|vfmsub\w*|vfnmadd\w*)\b")


def fma_instructions(dispatcher):
    """Assembly lines with FMA-type instructions in a kernel that has been called once (empty means none)."""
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
