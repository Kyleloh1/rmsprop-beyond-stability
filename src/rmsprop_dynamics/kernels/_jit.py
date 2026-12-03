"""numba decorators and the FMA check used by every compiled kernel.

Kernels compile with fastmath=False (IEEE semantics, no reassociation, no FMA
contraction), error_model='numpy' (division by zero gives inf/nan instead of
raising), cache=True and nogil=True. Kernels take every constant as an
argument; the only intrinsic that fuses is ``llvm_fma``, reserved for the
opt-in kernels with fused multiply-adds (fp_contract='fma') and for the
summation orders that reproduce fused library products of A x
(``kernels.sweeps.MATVEC_ORDERS`` and ``ensemble.block_extension.MATVEC_MODES``).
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
    """Fused multiply-add: returns a*b + c rounded once (LLVM ``llvm.fma.f64``); callable only in compiled code.

    Only the kernels with fused multiply-adds call it, to reproduce arrays that were computed
    with fused arithmetic; the reference kernels never do.
    """
    signature = types.float64(types.float64, types.float64, types.float64)

    def codegen(context, builder, sig, args):
        """Emit the LLVM call ``llvm.fma(a, b, c)``; numba calls this while it compiles a kernel."""
        function = builder.module.declare_intrinsic("llvm.fma", [ir.DoubleType()] * 3)
        return builder.call(function, list(args))

    return signature, codegen


@contextlib.contextmanager
def numba_threads(count):
    """Context manager that runs its block with ``count`` numba threads and then restores the previous number.

    A count of 0 or None leaves the number unchanged.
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
    """Compile a function with ``numba.njit`` and the settings ``JIT_OPTIONS`` of this module.

    Used as ``@jit`` or as ``@jit(option=value)``, where ``overrides`` replace single settings.
    """
    options = dict(JIT_OPTIONS, **overrides)
    if function is None:
        return lambda f: njit(**options)(f)
    return njit(**options)(function)


def jit_parallel(function=None, **overrides):
    """Compile like ``jit`` with ``parallel=True``, so that ``prange`` loops run on several threads.

    Different iterations of such a loop must write to different array entries.
    """
    return jit(function, parallel=True, **overrides)


_FMA = re.compile(r"\b(v?fn?m(add|sub)[a-z0-9.]*|fmla|fmls|vfmadd\w*|vfmsub\w*|vfnmadd\w*)\b")


def fma_instructions(dispatcher):
    """Return the assembly lines of a compiled kernel that contain a fused multiply-add instruction.

    ``dispatcher`` is a kernel that has been called at least once, so that its argument types are
    known. The kernel is compiled again for each of these types and its assembly is searched;
    an empty list means that it has no such instruction.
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
