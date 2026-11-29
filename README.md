# The Dynamics of RMSProp Beyond the Stability Threshold

Python code for the computations and figures in

> K. Loh, J. Mireles-James, M. Tao and Z. Xu, *The Dynamics of RMSProp Beyond the
> Stability Threshold*, submitted to SIAM Journal on Applied Dynamical Systems, 2026.

The paper studies RMSProp on a quadratic loss when the learning rate is too
large for convergence to the minimizer. The code computes period-two orbits,
invariant circles and tori with the parameterization method, continues them in
the learning rate, measures Lyapunov exponents, and runs the parameter surveys
for RMSProp and an autonomous version of Adam. Every figure and table of the
paper can be regenerated from this repository.

<p align="center">
  <img src="docs/images/bifurcation_diagram.png" width="62%" alt="Bifurcation diagram and leading Lyapunov exponent of RMSProp as the learning rate varies"/>
</p>
<p align="center"><em>Figure 3 of the paper: bifurcation diagram of the normalized RMSProp map and its leading finite-time Lyapunov exponent.</em></p>

<p align="center">
  <img src="docs/images/attractor_gallery.png" width="62%" alt="Six chaotic attractors of RMSProp projected to the first two coordinates"/>
</p>
<p align="center"><em>Figure SM9: chaotic attractors at six learning rates, with their leading Lyapunov exponents.</em></p>

## The map

For the loss $L(x)=\tfrac12 x^\top A x$ with $A$ symmetric positive definite,
RMSProp with learning rate $h$, memory decay $\beta$ and regularizer $\epsilon$ is

$$
v_{k+1}=\beta v_k+(1-\beta)(Ax_k)^{\odot 2},\qquad
x_{k+1}=x_k-h\,Ax_k\oslash\bigl(\sqrt[\odot]{v_{k+1}}+\epsilon\mathbf 1\bigr).
$$

Most computations use the normalized variables $X_k=x_k/h$ and
$W_k=\sqrt[\odot]{v_k}/h$, in which the iteration becomes

$$
W_{k+1}=\sqrt[\odot]{\beta W_k^{\odot2}+(1-\beta)(AX_k)^{\odot2}},\qquad
X_{k+1}=X_k-AX_k\oslash\bigl(W_{k+1}+c\mathbf 1\bigr),\qquad c=\epsilon/h .
$$

We call the map $G:(X_k,W_k)\mapsto(X_{k+1},W_{k+1})$ and its second iterate $P=G^2$. The main example uses
$\beta=0.98$, $\epsilon=10^{-7}$ and a fixed $3\times3$ matrix whose exact entries
are in [`inputs/frozen/model/exact_model.json`](inputs/frozen/model/exact_model.json).

## Installation

The code needs Python 3.12. From the repository folder:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pytest -q
```

`requirements.lock` pins NumPy, SciPy, Matplotlib and Numba. Comparing figures
also needs Poppler (`pdfinfo`, `pdftoppm`) and ImageMagick (`magick`).

## Reproducing the paper

```bash
.venv/bin/python reproduce.py run               # all figures and tables
.venv/bin/python reproduce.py verify            # summary of all checks
.venv/bin/python reproduce.py figures-compare   # paper and regenerated figures side by side
```

The full run takes about 5.3 hours with six threads on an Apple M4, most of it
in the three parameter surveys. Set `NUMBA_NUM_THREADS` to choose the
number of threads.
`reproduce.py run --quick` runs every computation with short windows in a few
minutes, as an installation check. To regenerate one result, give the name of
its script, or the start of the name, for example

```bash
.venv/bin/python reproduce.py run fig10            # Figure 10 and the scripts it reads from
```

Each figure, table and shared computation has one script in `scripts/`, named
after the paper item it produces. A script lists the files it reads in
`INPUTS` and the files it writes in `OUTPUTS` at its top, and
[`scripts/README.md`](scripts/README.md) collects these lists for every script.
A script writes its data, figures and a record of its checks (`receipt.json`)
to `outputs/<script>/`, and `verify` collects the records in
[`docs/VERIFICATION_REPORT.md`](docs/VERIFICATION_REPORT.md).
`figures-compare` renders each regenerated figure next to the one in the paper
(`reference/paper_figures/`) and writes an index to
`outputs/figure_comparison/INDEX.md`. Of the 34 figures, 25 come out
pixel-identical to the printed ones at 110 dpi. The other nine show the same
data with small differences in layout, because the printed versions were
restyled after they were computed. Figures 6, 13 and SM6 were drawn in MATLAB.

## Where to start

To check the code against the paper, read these first.

1. [`src/rmsprop_dynamics/model/maps.py`](src/rmsprop_dynamics/model/maps.py): the RMSProp map $G$ and its second iterate $P$.
2. [`src/rmsprop_dynamics/model/adam.py`](src/rmsprop_dynamics/model/adam.py): the autonomous Adam map.
3. [`scripts/circles_and_tori/fig05_four_circles.py`](scripts/circles_and_tori/fig05_four_circles.py): a typical figure script.
4. [`scripts/surveys/fig10_h_beta_atlas.py`](scripts/surveys/fig10_h_beta_atlas.py): a parameter survey.

The library in `src/` holds the methods these scripts call. A reader does not need
`maintainers/`, `paper_map.toml` or `tests/` to follow a computation.

## Exploring other orbits

[`explore/explore_orbit.py`](explore/README.md) plots one orbit of RMSProp in
dimension 1 to 5 for a Hessian, learning rate, initial state and window of
iterates that you choose, and computes its full Lyapunov spectrum and
Kaplan-Yorke dimension over the window. Without options it uses the paper's
setting for each dimension. `explore/explore_adam_orbit.py` does the same for the
autonomous Adam map, with the momentum beta1 as a further option.

```bash
.venv/bin/python explore/explore_orbit.py --d 3 --h 1.06e-6 --start 100000 --end 1100000
.venv/bin/python explore/explore_adam_orbit.py --d 3 --h 1.92e-6 --beta1 0.01
```

## Where each figure comes from

[`paper_map.toml`](paper_map.toml) lists the script behind every figure and
table, including the supplement, and [`scripts/README.md`](scripts/README.md)
gives the files each script reads and writes. For the main text:

| Paper | Script | Content |
|---|---|---|
| Figure 1 | `fig01_high_h_scaling` | orbit radii for large learning rates |
| Figure 2 | `fig02_corner_continuation` | period-two branches continued from the corners |
| Figure 3 | `fig03_master_bifurcation` | bifurcation diagram and leading Lyapunov exponent |
| Figure 4 | `fig04_primary_circle_birth` | birth of the primary invariant circle |
| Figure 5 | `fig05_four_circles` | four circle pairs at $h=1.0514\times10^{-6}$ |
| Figure 6 | `fig06_attracting_saddle_tori` | attracting and saddle invariant tori |
| Figure 7 | `fig07_chaotic_attractor_h1p06` | chaotic attractor at $h=1.06\times10^{-6}$ |
| Figure 8 | `fig08_second_doubling_cascade` | second torus-doubling sequence |
| Figure 9 | `fig09_hessian_orientation_atlas` | survey over Hessian orientations |
| Figure 10 | `fig10_h_beta_atlas` | survey over $(h,\beta)$ |
| Figure 11 | `fig11_d2_coexistence` | dimension two |
| Figure 12 | `fig12_d4_d5` | coupled extensions to dimensions four and five |
| Figures 13, 14 | `fig13_fixed_learning_rate`, `fig14_loss_triggered_schedule` | fixed and adaptive learning rates |
| Figures 15, 16 | `fig15_adam_small_momentum_circles`, `fig16_adam_circle_continuation` | circles continued into Adam |
| Figure 17 | `fig17_adam_h_beta1_atlas` | survey over $(h,\beta_1)$ for Adam |
| Table 1 | `tab01_common_circles` | invariant circles at $h=1.0514\times10^{-6}$ |

## Repository layout

```
scripts/               one script per figure, table or shared computation;
                       README.md lists what each one reads and writes
  period_two/          large learning rates and the period-two branches
  circles_and_tori/    invariant circles and tori, their normal exponents
  routes_to_chaos/     bifurcation diagram, doubling sequences, chaotic orbits
  surveys/             the (h, beta) and Hessian-orientation surveys
  extensions/          dimensions two, four and five; learning-rate schedules
  adam/                circles continued into Adam and the Adam survey
src/rmsprop_dynamics/  the library
  model/               the RMSProp and Adam maps, the matrices, the exact model
  kernels/             compiled (Numba) trajectory, sweep and survey kernels
  period_two/          period-two orbits near threshold and from the corners
  circles/, tori/      Fourier parameterization, Newton's method, continuation,
                       normal bundles and normal Lyapunov exponents
  ensemble/            Lyapunov exponents along trajectories and over grids
  diagnostics/         classification rules and checks against printed values
  plotting/            figure styles
reproduce.py           runs the scripts, collects checks, compares figures
inputs/frozen/         saved inputs: initial guesses, grids, long runs, hashes
reference/             the figures and numbers as printed in the paper
explore/               the orbit explorers for RMSProp and Adam (any d, h, start, window)

Supporting files a reader can skip:
paper_map.toml         figure and table -> script, used by reproduce.py
docs/                  conventions, references, verification report
tests/                 unit and regression tests
maintainers/           the generator of the survey kernels
```

## Numerical notes

All computations are in binary64 floating point and are reproducible on the
tested setup. They are numerical evidence, not interval-validated proofs. The
Lyapunov exponents use QR reorthonormalization. Every exponent that the paper
prints, plots or uses for a classification is measured over $10^7$ iterations of
the map being iterated ($G$, $G_{\beta_1}$ for Adam, or $P$ for circles and tori)
after discarding at least 100,000 iterations. Some scans in Table SM7, Table SM8
and Figure SM3 carry the final state from one learning rate to the next over
hundreds of rates and take many hours, so the scripts replay their saved
results from `inputs/frozen/` and check them against the paper.
[`docs/APPENDIX_A_POINTERS.md`](docs/APPENDIX_A_POINTERS.md) says how each row of
Table SM7 is covered, and [`inputs/frozen/PROVENANCE.md`](inputs/frozen/PROVENANCE.md)
lists every saved input with its source and hash.

A few chaotic orbits depend on the order of floating-point operations. The
scripts that reproduce them fix that order, as described in
[`docs/CONVENTIONS.md`](docs/CONVENTIONS.md). The
[developer guide](docs/DEVELOPER_GUIDE.md) describes how a script is written,
and [`docs/REFERENCES.md`](docs/REFERENCES.md) lists the methods with the
modules that implement them.

## Citation

```bibtex
@unpublished{loh2026rmsprop,
  author = {Loh, Kyle and Mireles-James, Jason and Tao, Molei and Xu, Zhenghao},
  title  = {The Dynamics of {RMSProp} Beyond the Stability Threshold},
  note   = {Submitted to SIAM Journal on Applied Dynamical Systems},
  year   = {2026}
}
```

## Acknowledgments

J. D. Mireles-James was partially supported by NSF grant DMS-2307987. M. Tao
was partially supported by NSF grant DMS-2513699 and DOE grants DE-SC0026274
and DE-NA0004261.

## License

MIT. See [LICENSE](LICENSE).
