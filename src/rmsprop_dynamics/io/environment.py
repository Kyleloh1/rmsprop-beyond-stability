"""Record of the software environment written into every receipt."""

import os
import platform
import sys


def environment_record():
    """JSON-friendly record of the interpreter, library versions, BLAS vendor and numba threads.

    Versions are None for libraries that cannot be imported; numba_threads_env is NUMBA_NUM_THREADS
    when set.
    """
    record = dict(python=sys.version.split()[0], platform=platform.platform(),
                  machine=platform.machine())
    for name in ("numpy", "scipy", "matplotlib", "numba", "llvmlite"):
        try:
            module = __import__(name)
            record[name] = getattr(module, "__version__", "unknown")
        except Exception:  # pragma: no cover - optional dependency
            record[name] = None
    try:
        import numpy as np
        config = np.show_config(mode="dicts")
        blas = config.get("Build Dependencies", {}).get("blas", {})
        record["blas"] = f"{blas.get('name')} {blas.get('version')}"
    except Exception:  # pragma: no cover
        record["blas"] = None
    record["numba_threads_env"] = os.environ.get("NUMBA_NUM_THREADS")
    try:
        import numba
        record["numba_threads"] = numba.get_num_threads()
    except Exception:  # pragma: no cover - numba is a required dependency
        record["numba_threads"] = None
    return record
