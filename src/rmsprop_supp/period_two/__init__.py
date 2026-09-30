"""Symmetric period-two orbits of the normalized RMSProp map (Figures 2 and 4).

Modules
-------
symmetric      the reduced equation A X = 2cX/(1-2|X|), corner classes and seeds,
               fixed-parameter solvers, full-map orbit evaluation and Floquet
               multipliers eig(DG(z_odd) DG(z_even)) with the legacy stability labels
continuation   pseudo-arclength continuation in (X, kappa = 1/rho) with the legacy
               step control, fold refinement and unit-circle crossings
corners        the four-corner experiment of Figure 2 (seeds, paths, markers, sheets)
crossing       the primary orbit and its unit-modulus crossing h_c (Figure 4)
requalify      re-evaluation of a stored branch table under another matrix

All computations are binary64 floating-point diagnostics (REPRODUCIBLE_FLOATING_POINT).
"""
