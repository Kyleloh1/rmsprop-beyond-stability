# References

The methods implemented in this repository, with the modules that use them. Every DOI below was resolved through the Crossref API (doi.org for the arXiv DOI) on 2026-11-18, and the authors, title, year, volume and pages were checked against the record.

## The paper

Kyle Loh, Jason Mireles-James, Molei Tao and Zhenghao Xu. *The Dynamics of RMSProp Beyond the Stability Threshold.* Manuscript draft for SIAM Journal on Applied Dynamical Systems, November 18, 2026.

## Optimizers

- **RMSProp.** T. Tieleman and G. Hinton. Lecture 6e—RMSProp: Divide the gradient by a running average of its recent magnitude. *COURSERA: Neural Networks for Machine Learning*, 2012. No DOI. Used by `model/maps.py`.
- **Adam.** D. P. Kingma and J. Ba. Adam: A method for stochastic optimization. *International Conference on Learning Representations (ICLR)*, 2015. arXiv:1412.6980, doi [10.48550/arXiv.1412.6980](https://doi.org/10.48550/arXiv.1412.6980). Used by `model/adam.py`, `kernels/adam.py`, `circles/adam_circle.py`.
- **Stability below the threshold.** N. Dimitrieski, M. C. Honecker, C. Scherer and C. Ebenbauer. Global stability and step size robustness of RMSProp. *IEEE Control Systems Letters* 10 (2026), 1771–1776. doi [10.1109/LCSYS.2026.3708737](https://doi.org/10.1109/LCSYS.2026.3708737). The threshold h_* = 2ε/λ_max appears in `model/matrices.py` and `period_two/`.

## Lyapunov exponents

- G. Benettin, L. Galgani, A. Giorgilli and J.-M. Strelcyn. Lyapunov characteristic exponents for smooth dynamical systems and for Hamiltonian systems; a method for computing all of them. Part 1: Theory. *Meccanica* 15 (1980), 9–20. doi [10.1007/BF02128236](https://doi.org/10.1007/BF02128236).
- G. Benettin, L. Galgani, A. Giorgilli and J.-M. Strelcyn. Part 2: Numerical application. *Meccanica* 15 (1980), 21–30. doi [10.1007/BF02128237](https://doi.org/10.1007/BF02128237).

The QR (Gram–Schmidt) reorthonormalization of tangent vectors is used for every finite-time exponent: `ensemble/batch_ftle.py`, `ensemble/block_extension.py`, `kernels/trajectories.py`, `kernels/sweeps.py`, `kernels/atlases.py`, `kernels/orientation.py`, `kernels/lowdim.py`, `kernels/adam.py`.

## Invariant circles and tori

- **Parameterization method.**
  - À. Haro, M. Canadell, J.-Ll. Figueras, A. Luque and J. M. Mondelo. *The Parameterization Method for Invariant Manifolds: From Rigorous Results to Effective Computations.* Applied Mathematical Sciences 195, Springer, 2016. doi [10.1007/978-3-319-29662-3](https://doi.org/10.1007/978-3-319-29662-3).
  - X. Cabré, E. Fontich and R. de la Llave. The parameterization method for invariant manifolds I: Manifolds associated to non-resonant subspaces. *Indiana Univ. Math. J.* 52 (2003), 283–328. doi [10.1512/iumj.2003.52.2245](https://doi.org/10.1512/iumj.2003.52.2245).
  - X. Cabré, E. Fontich and R. de la Llave. II: Regularity with respect to parameters. *Indiana Univ. Math. J.* 52 (2003), 329–360. doi [10.1512/iumj.2003.52.2407](https://doi.org/10.1512/iumj.2003.52.2407).
  - X. Cabré, E. Fontich and R. de la Llave. III: Overview and applications. *J. Differential Equations* 218 (2005), 444–515. doi [10.1016/j.jde.2004.12.003](https://doi.org/10.1016/j.jde.2004.12.003).
  - À. Haro and R. de la Llave. A parameterization method for the computation of invariant tori and their whiskers in quasi-periodic maps: Rigorous results. *J. Differential Equations* 228 (2006), 530–579. doi [10.1016/j.jde.2005.10.005](https://doi.org/10.1016/j.jde.2005.10.005).
  - À. Haro and R. de la Llave. … Explorations and mechanisms for the breakdown of hyperbolicity. *SIAM J. Appl. Dyn. Syst.* 6 (2007), 142–207. doi [10.1137/050637327](https://doi.org/10.1137/050637327).

  Fourier collocation of the invariance equations of circle pairs and tori, with Newton's method and phase or gauge conditions: `circles/fourier.py`, `circles/correct.py`, `circles/adam_circle.py`, `tori/fourier2.py`, `tori/correct.py`, `tori/invariance.py`.
- **Normal behaviour of invariant curves.** À. Jorba. Numerical computation of the normal behaviour of invariant curves of n-dimensional maps. *Nonlinearity* 14 (2001), 943–976. doi [10.1088/0951-7715/14/5/303](https://doi.org/10.1088/0951-7715/14/5/303). The normal cocycle along a circle and its exponents: `circles/cocycle.py`, `tori/normal.py`.
- **Weighted Birkhoff averages.**
  - S. Das, Y. Saiki, E. Sander and J. A. Yorke. Quantitative quasiperiodicity. *Nonlinearity* 30 (2017), 4111–4140. doi [10.1088/1361-6544/aa84c2](https://doi.org/10.1088/1361-6544/aa84c2).
  - D. Blessing and J. D. Mireles James. Weighted Birkhoff averages and the parameterization method. *SIAM J. Appl. Dyn. Syst.* 23 (2024), 1766–1804. doi [10.1137/23M1579546](https://doi.org/10.1137/23M1579546).

  The weights and the weighted normal rates: `circles/cocycle.py` (`birkhoff_weights`), `tori/normal.py`. Following the paper, the circle and torus computations use the parameterization method of Haro et al. together with the weighted Birkhoff averages of Das, Saiki, Sander and Yorke, as extended by Blessing and Mireles James.

## Continuation, linear algebra and root finding

- **Pseudo-arclength continuation.**
  - H. B. Keller. Numerical solution of bifurcation and nonlinear eigenvalue problems. In P. H. Rabinowitz, ed., *Applications of Bifurcation Theory*, Academic Press, New York, 1977, 359–384. No DOI.
  - H. B. Keller. Global homotopies and Newton methods. In C. de Boor and G. H. Golub, eds., *Recent Advances in Numerical Analysis*, Academic Press, 1978, 73–94. doi [10.1016/B978-0-12-208360-0.50009-7](https://doi.org/10.1016/B978-0-12-208360-0.50009-7).

  Used by `period_two/continuation.py`, `circles/continuation.py` and `circles/adam_circle.py`.
- **GMRES.** Y. Saad and M. H. Schultz. GMRES: A generalized minimal residual algorithm for solving nonsymmetric linear systems. *SIAM J. Sci. Stat. Comput.* 7 (1986), 856–869. doi [10.1137/0907058](https://doi.org/10.1137/0907058). The Newton–Krylov torus correction in `tori/correct.py` (through `scipy.sparse.linalg.gmres`).
- **Bifurcation vocabulary.** Yu. A. Kuznetsov. *Elements of Applied Bifurcation Theory*, 3rd ed. Applied Mathematical Sciences 112, Springer, 2004. doi [10.1007/978-1-4757-3978-7](https://doi.org/10.1007/978-1-4757-3978-7). Complex multiplier crossings and period doubling in `period_two/crossing.py` and the circle and torus classifications. These are numerical observations, not validated bifurcations.

## Parameter surveys

- J. A. C. Gallas. Structure of the parameter space of the Hénon map. *Phys. Rev. Lett.* 70 (1993), 2714–2717. doi [10.1103/PhysRevLett.70.2714](https://doi.org/10.1103/PhysRevLett.70.2714). Detection of fixed-point and period-p behaviour by comparing states p iterates apart, as in Section 6.3.1 of the paper: `diagnostics/survey.py`.
- M. J. Feigenbaum. Quantitative universality for a class of nonlinear transformations. *J. Stat. Phys.* 19 (1978), 25–52. doi [10.1007/BF01020332](https://doi.org/10.1007/BF01020332). Cited by the paper for the ratios of successive doubling values.

## Software

- C. R. Harris et al. Array programming with NumPy. *Nature* 585 (2020), 357–362. doi [10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2).
- P. Virtanen et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods* 17 (2020), 261–272. doi [10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2).
- J. D. Hunter. Matplotlib: A 2D graphics environment. *Computing in Science & Engineering* 9 (2007), 90–95. doi [10.1109/MCSE.2007.55](https://doi.org/10.1109/MCSE.2007.55).
- S. K. Lam, A. Pitrou and S. Seibert. Numba: A LLVM-based Python JIT compiler. *Proceedings of the Second Workshop on the LLVM Compiler Infrastructure in HPC*, ACM, 2015, 1–6. doi [10.1145/2833157.2833162](https://doi.org/10.1145/2833157.2833162).

## Code conventions

The methods and the organization of this library follow the unpublished MATLAB codes of J. D. Mireles-James for the parameterization method, invariant circles and their bundles, and numerical continuation, which the authors used in their earlier computations. The library is a separate Python implementation of those methods and does not contain code copied from the MATLAB codes. It keeps their conventions: explicit path setup (`paths.setup_project_paths`), result records with a schema (`results.ResultBase`), namespaced error identifiers (`errors.require`) and the centered Fourier coefficient layout described in [CONVENTIONS.md](CONVENTIONS.md). For the method, see also the Blessing and Mireles James paper above.
