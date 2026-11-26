"""Numerical constants, pinned by their exact binary64 bit patterns.

Several legacy programs used *different* binary64 values for the same
mathematical quantity. The difference matters for bitwise reproduction, so
each constant below is written as a hex float and each kernel states which
one it uses.

Constants
---------
BETA                    0.98                      memory decay of the second moment
ONE_MINUS_BETA_RUNTIME  1.0 - 0.98 (= 0.020000000000000018)
                        used by kernel.cpp, model.py, run_comparison.py,
                        the Adam kernels and the Euler / low-dimensional kernels
ONE_MINUS_BETA_LITERAL  the literal 0.02 (5 ulp below the runtime value)
                        used by asym_master_sweep.cpp, plot_asym_d4_d5.py,
                        plot_asym_adaptive.py and the odd-parity reconstruction
                        in plot_asym_high_h_scaling.py / plot_asym_supplement_nonadam.py
EPSILON                 1e-7
H_COMMON                1.0514e-6 exactly as 0x1.1a3ba86837a39p-20; the common
                        learning rate of Sections 7.1-7.2 (seed files store h one ulp
                        lower, 0x1.1a3ba86837a38p-20; all solves use H_COMMON)
C_PERIOD2               1/37.5, epsilon/h used by period2.cpp (Fig. 11)
C_D2_PORTRAIT           1e-7/3.75e-6, epsilon/h used by the d=2 portrait (Fig. 11)
H_STAR_OUTSIDE          2e-7/1.18, the legacy threshold 2 eps/lambda_max written
                        with the rounded eigenvalue 1.18 (A_sym has the same
                        eigenvalues to about 1e-16)
H_STAR_INSIDE           2 sqrt(1e-7)/1.18, the epsilon-inside threshold
START_Z0                (0.3, 0.4, -0.3, 0.2, 0.2, 0.2), historical start state
EXACT_MODEL_SHA256      SHA-256 of inputs/frozen/model/exact_model.json
"""

BETA = float.fromhex("0x1.f5c28f5c28f5cp-1")
ONE_MINUS_BETA_RUNTIME = float.fromhex("0x1.47ae147ae1480p-6")
ONE_MINUS_BETA_LITERAL = float.fromhex("0x1.47ae147ae147bp-6")
EPSILON = float.fromhex("0x1.ad7f29abcaf48p-24")
H_COMMON = float.fromhex("0x1.1a3ba86837a39p-20")
H_COMMON_SEED_FILES = float.fromhex("0x1.1a3ba86837a38p-20")
C_PERIOD2 = float.fromhex("0x1.b4e81b4e81b4fp-6")
C_D2_PORTRAIT = float.fromhex("0x1.b4e81b4e81b4ep-6")
H_STAR_OUTSIDE = float.fromhex("0x1.6bfaf395ed14ap-23")
H_STAR_INSIDE = float.fromhex("0x1.1901eb4bf29b5p-11")
START_Z0 = (0.3, 0.4, -0.3, 0.2, 0.2, 0.2)
PAPER_START_Z0 = START_Z0[:3] + (0.0,) * 3
PAPER_ADAM_START = PAPER_START_Z0[:3] + (0.0,) * 6
EXACT_MODEL_SHA256 = "1246b259d022ae164b3c01e2fc77b8f01bbdc90b6e38adb0dbde89f77774aa50"

# Self-checks: the hex patterns must equal the decimal expressions used by the
# legacy code. They run at import time, are cheap, and use ``require`` so that
# they survive ``python -O``.
from .errors import require  # noqa: E402

for _name, _pinned, _decimal in (
        ("BETA", BETA, 0.98), ("ONE_MINUS_BETA_RUNTIME", ONE_MINUS_BETA_RUNTIME, 1.0 - 0.98),
        ("ONE_MINUS_BETA_LITERAL", ONE_MINUS_BETA_LITERAL, 0.02), ("EPSILON", EPSILON, 1e-7),
        ("H_COMMON", H_COMMON, 1.0514e-6), ("C_PERIOD2", C_PERIOD2, 1 / 37.5),
        ("C_D2_PORTRAIT", C_D2_PORTRAIT, 1e-7 / 3.75e-6), ("H_STAR_OUTSIDE", H_STAR_OUTSIDE, 2e-7 / 1.18),
        ("H_STAR_INSIDE", H_STAR_INSIDE, 2 * (1e-7) ** 0.5 / 1.18)):
    require(_pinned == _decimal, "rmsprop_dynamics:constants:BitPatternMismatch",
            f"{_name} bit pattern differs from its decimal definition")
del _name, _pinned, _decimal
