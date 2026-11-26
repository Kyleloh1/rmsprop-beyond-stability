"""Invariant circles of G and P = G o G.

Modules
-------
fourier       grid and centered Fourier conventions, spectral shift and derivative,
              resampling, tail ratio, phase alignment of two circle pairs
correct       Newton correction of a circle pair (K1, K2, omega) at fixed h
              (dense Jacobian, phase condition, damped line search, in-place LU)
continuation  amplitude-anchored Newton near a Neimark-Sacker point, continuation
              in amplitude and in h
quality       off-grid and FFT invariance defects, Fourier tails, the numerical
              acceptance gate, and ``solve_and_verify`` (correct + checks)
cocycle       normal return cocycle, weighted-Birkhoff normal rates
              (``normal_rates``, ``normal_rate_trials``, ``cocycle_rates``)
project       distance and phase of points relative to a circle pair
adam_circle   invariant circles of the autonomous Adam return map and their
              continuation in beta1 (Section 9.1)

Every module docstring states its equations, conventions, arithmetic, what is
not claimed and its legacy source. All results are REPRODUCIBLE_FLOATING_POINT.
"""
