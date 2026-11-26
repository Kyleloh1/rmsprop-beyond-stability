# Table SM1, Fourier grids and invariance errors

Assembles grid sizes and fresh one-step invariance checks from the shared circle and torus solvers. The residuals are compared at the order and scale of the published values because the fresh Newton centers and floating-point rounding can change the maximum at the last digits.

Run `python reproduce.py run tabSM01_fourier_settings`. The receipt records input hashes and verification results. The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../../docs/VERIFICATION_REPORT.md).
