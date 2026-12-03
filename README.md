# The Dynamics of RMSProp Beyond the Stability Threshold

Python code for the computations and figures in

> K. Loh, J. Mireles-James, M. Tao and Z. Xu, *The Dynamics of RMSProp Beyond the
> Stability Threshold*, submitted to SIAM Journal on Applied Dynamical Systems, 2026.

In the paper we study RMSProp on a quadratic loss when the learning rate is too
large for convergence to the minimizer. With this code we compute period-two
orbits, invariant circles and tori with the parameterization method, continue
them in the learning rate, measure Lyapunov exponents, and run the parameter
surveys for RMSProp and an autonomous version of Adam. Every figure and table of
the paper can be regenerated from this repository.

<p align="center">
  <img src="docs/images/bifurcation_diagram.png" width="62%" alt="Bifurcation diagram and leading Lyapunov exponent of RMSProp as the learning rate varies"/>
</p>
<p align="center"><em>Figure 3 of the paper: bifurcation diagram of the normalized RMSProp map and its leading finite-time Lyapunov exponent.</em></p>

<p align="center">
  <img src="docs/images/attractor_gallery.png" width="62%" alt="Six chaotic attractors of RMSProp projected to the first two coordinates"/>
</p>
<p align="center"><em>Figure SM9: chaotic attractors at six learning rates, with their leading Lyapunov exponents.</em></p>

## Where to start

Each figure has its own script in `scripts/`, named after it
(`fig05_four_circles.py` makes Figure 5). Tables and numbers in the text are
checked by scripts named after them (`tab...`, `text_...`), some of which use
shared computations (`compute_...`) or read saved runs from `inputs/saved/`;
Table SM7 uses several scripts (see [`docs/TABLE_SM7.md`](docs/TABLE_SM7.md)). To check
the code against the paper, we suggest reading these first.

1. [`src/rmsprop_dynamics/model/maps.py`](src/rmsprop_dynamics/model/maps.py): the RMSProp map $G$ and its second iterate $P$.
2. [`src/rmsprop_dynamics/model/adam.py`](src/rmsprop_dynamics/model/adam.py): the autonomous Adam map.
3. [`scripts/circles_and_tori/fig05_four_circles.py`](scripts/circles_and_tori/fig05_four_circles.py): a typical figure script.
4. [`scripts/surveys/fig10_h_beta_atlas.py`](scripts/surveys/fig10_h_beta_atlas.py): a parameter survey.

The scripts call our library in `src/rmsprop_dynamics/`. We keep saved inputs in
`inputs/saved/`, and the figures and numbers as printed in the paper in
`reference/`. [`scripts/README.md`](scripts/README.md) lists every script with the
files it reads and writes. In `explore/` there are two further scripts, not used
for the paper, that plot an orbit of RMSProp or Adam for parameters you choose
and compute its Lyapunov exponents. We describe them in
[Exploring other orbits](#exploring-other-orbits) below.

## The map

We consider the loss $L(x)=\tfrac12 x^\top A x$ with $A$ symmetric positive
definite. On this loss, RMSProp with learning rate $h$, memory decay $\beta$ and regularizer $\epsilon$ is

$$
v_{k+1}=\beta v_k+(1-\beta)(Ax_k)^{\odot 2},\qquad
x_{k+1}=x_k-h\,Ax_k\oslash\bigl(\sqrt[\odot]{v_{k+1}}+\epsilon\mathbf 1\bigr).
$$

In most computations we use the normalized variables $X_k=x_k/h$ and
$W_k=\sqrt[\odot]{v_k}/h$, in which the iteration becomes

$$
W_{k+1}=\sqrt[\odot]{\beta W_k^{\odot2}+(1-\beta)(AX_k)^{\odot2}},\qquad
X_{k+1}=X_k-AX_k\oslash\bigl(W_{k+1}+c\mathbf 1\bigr),\qquad c=\epsilon/h .
$$

We call the map $G:(X_k,W_k)\mapsto(X_{k+1},W_{k+1})$ and its second iterate $P=G^2$. In the main example we take
$\beta=0.98$, $\epsilon=10^{-7}$ and a fixed $3\times3$ matrix, whose exact entries
are in [`inputs/saved/model/exact_model.json`](inputs/saved/model/exact_model.json).

## Installation

We use Python 3.12. From the repository folder:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pytest -q
```

`requirements.lock` pins the versions of NumPy, SciPy, Matplotlib and Numba that
we ran with. To compare figures you also need Poppler (`pdfinfo`, `pdftoppm`) and
ImageMagick (`magick`).

## Reproducing the paper

```bash
.venv/bin/python reproduce.py run               # all figures and tables
.venv/bin/python reproduce.py verify            # summary of all checks
.venv/bin/python reproduce.py figures-compare   # paper and regenerated figures side by side
```

On an Apple M4 with six threads the full run took us about 5.3 hours, most of it
in the three parameter surveys. Set `NUMBA_NUM_THREADS` to choose the
number of threads.
`reproduce.py run --quick` runs every computation with far fewer iterations in a
few minutes, and we use it to check an installation. To regenerate one result,
give the name of its script, or the start of the name, for example

```bash
.venv/bin/python reproduce.py run fig01 --quick    # Figure 1 with fewer iterations, in seconds
.venv/bin/python reproduce.py run fig05            # Figure 5 and the scripts whose output it uses, about 5 minutes
```

At the top of each script we list the files it reads in `INPUTS` and the files
it writes in `OUTPUTS`, and [`scripts/README.md`](scripts/README.md) collects
these lists for every script. Each script compares its results with the values
printed in the paper. It writes its data, its figures and a file `receipt.json`,
which lists these comparisons and whether each one passed, to
`outputs/<script>/`. After a run, the command `verify` gathers the comparisons of
all scripts in `docs/VERIFICATION_REPORT.md`.
`figures-compare` renders each regenerated figure next to the one in the paper
(`reference/paper_figures/`) and writes an index to
`outputs/figure_comparison/INDEX.md`. In our runs, 25 of the 34 figures come out
pixel-identical to the printed ones at 110 dpi. The other nine show the same
data with small differences in layout, such as fonts and the placement of labels.

Some comparisons require a computed array to equal ours exactly, to the last
bit. We ran them on a Mac with Apple silicon. On another system the math library
can change the last digits of a result, so there an inexact match is reported
only as a warning. The comparisons that allow a stated tolerance then decide
whether the result agrees with the paper.

## Exploring other orbits

[`explore/explore_orbit.py`](explore/explore_orbit.py) plots one orbit of RMSProp in
dimension 1 to 5 for a Hessian, learning rate, initial state and range of
iterations that you choose, and computes its full Lyapunov spectrum and
Kaplan-Yorke dimension over that range. Without options it uses the setting we
use in the paper for each dimension. `explore/explore_adam_orbit.py` does the
same for the autonomous Adam map, with the momentum beta1 as a further option. We
wrote these for readers who want to look at orbits the paper does not show.

```bash
.venv/bin/python explore/explore_orbit.py --d 3 --h 1.06e-6 --start 100000 --end 1100000
.venv/bin/python explore/explore_adam_orbit.py --d 3 --h 1.92e-6 --beta1 0.01
```

## Where each figure comes from

In [`paper_map.toml`](paper_map.toml) we list the script behind every figure
and table, including the supplement, and [`scripts/README.md`](scripts/README.md)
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

## Numerical notes

We do all computations in double precision, and they are reproducible on the
setup we tested. They are numerical evidence, not computer-assisted proofs. We
compute Lyapunov exponents with the standard QR method. Most exponents in the
paper, and all of those in the three parameter surveys, are measured over $10^7$
iterations of the map being iterated ($G$, $G_{\beta_1}$ for Adam, or $P$ for
circles and tori) after discarding at least 100,000 iterations. The paper states
the other windows: Figure SM1 compares shorter runs, Tables SM4 and SM5 add
checks over $10^6$ iterations, and Table SM7 includes runs of $2\times10^8$
iterations of $P$. Some scans in
Table SM7, Table SM8 and Figure SM3 start each learning rate from the final state
at the previous one, over hundreds of learning rates, and take many hours. For
these the scripts read our saved results from `inputs/saved/` instead of
recomputing them, and compare them with the paper.
[`docs/TABLE_SM7.md`](docs/TABLE_SM7.md) says how the code
checks each row of Table SM7, and [`inputs/saved/PROVENANCE.md`](inputs/saved/PROVENANCE.md)
lists every saved input with where it came from and a checksum.

We note that certain chaotic orbits depend on the order of floating-point
operations. The scripts that reproduce them fix that order, as we describe in
[`docs/CONVENTIONS.md`](docs/CONVENTIONS.md). The
[developer guide](docs/DEVELOPER_GUIDE.md) describes how we write a script, and
[`docs/REFERENCES.md`](docs/REFERENCES.md) lists the methods we use with the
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
