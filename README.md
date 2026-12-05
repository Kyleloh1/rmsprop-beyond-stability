# The Dynamics of RMSProp Beyond the Stability Threshold

Python code for the computations and figures in

> K. Loh, J. Mireles-James, M. Tao and Z. Xu, *The Dynamics of RMSProp Beyond the
> Stability Threshold*, submitted to SIAM Journal on Applied Dynamical Systems, 2026.

In the paper we study RMSProp on a quadratic loss when the learning rate is too
large for convergence to the minimizer. With this code we compute period-two
orbits, invariant circles and tori with the parameterization method, continue
them in the learning rate, measure Lyapunov exponents, and run the parameter
surveys for RMSProp and an autonomous version of Adam. Every figure and table of
the paper is generated or checked by code in this repository.

<p align="center">
  <img src="docs/images/bifurcation_diagram.png" width="62%" alt="Bifurcation diagram and leading Lyapunov exponent of RMSProp as the learning rate varies"/>
</p>
<p align="center"><em>Figure 3 of the paper: bifurcation diagram of the normalized RMSProp map and its leading finite-time Lyapunov exponent.</em></p>

https://github.com/user-attachments/assets/132e2af0-f7b6-4612-ac30-79b39c953b60

<p align="center"><em>The second torus-doubling sequence of Figure 8, as the learning rate increases from 1.950×10<sup>−6</sup> to 1.9625×10<sup>−6</sup>. Left: one component of the period-two circle, projected to (X<sub>1</sub>, X<sub>2</sub>); right: the outlined box, enlarged.</em></p>

https://github.com/user-attachments/assets/b830762e-5ee1-43f1-a268-1dd443f6d0ed

<p align="center"><em>The chaotic attractor of Figure 7 at h = 1.06×10<sup>−6</sup>, traced one step of G at a time; each step moves between the two components of the period-two attractor. Left: (X<sub>1</sub>, X<sub>2</sub>) and the scaled loss L/h<sup>2</sup>, over the loss on the slice X<sub>3</sub> = 0; middle: (X<sub>1</sub>, X<sub>2</sub>, X<sub>3</sub>); right: the memory variables (W<sub>1</sub>, W<sub>2</sub>, W<sub>3</sub>).</em></p>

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

The full run took us about 5.3 hours on an Apple M4 with six threads (set
`NUMBA_NUM_THREADS`), most of it in the three parameter surveys.
`reproduce.py run --quick` runs every computation with far fewer iterations in a
few minutes, and we use it to check an installation. To regenerate one result,
give the name of its script, or the start of the name, for example

```bash
.venv/bin/python reproduce.py run fig01 --quick    # Figure 1 with fewer iterations, in seconds
.venv/bin/python reproduce.py run fig05            # Figure 5 and the scripts whose output it uses, about 5 minutes
```

Each script compares its results with the values printed in the paper and
writes them to `outputs/<script>/`, and `verify` gathers the comparisons of all
scripts in `docs/VERIFICATION_REPORT.md`.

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

## Reading the code

Each figure has its own script in `scripts/`, named after it
(`fig05_four_circles.py` makes Figure 5), and the tables and numbers in the text
are checked by scripts named in the same way (`tab...`, `text_...`). The scripts
call our library in `src/rmsprop_dynamics/`. To check the code against the paper,
we suggest reading these files first.

1. [`src/rmsprop_dynamics/model/maps.py`](src/rmsprop_dynamics/model/maps.py): the RMSProp map $G$ and its second iterate $P$.
2. [`src/rmsprop_dynamics/model/adam.py`](src/rmsprop_dynamics/model/adam.py): the autonomous Adam map.
3. [`scripts/circles_and_tori/fig05_four_circles.py`](scripts/circles_and_tori/fig05_four_circles.py): a typical figure script.
4. [`scripts/surveys/fig10_h_beta_atlas.py`](scripts/surveys/fig10_h_beta_atlas.py): a parameter survey.

[`docs/CONVENTIONS.md`](docs/CONVENTIONS.md) gives the map, the arithmetic, how
we measure Lyapunov exponents and which results are checked from saved runs. The
[developer guide](docs/DEVELOPER_GUIDE.md) describes how we write a script, and
[`docs/REFERENCES.md`](docs/REFERENCES.md) lists the methods we use with the
modules that implement them.

## Exploring other orbits

[`explore/explore_orbit.py`](explore/explore_orbit.py) plots one orbit of RMSProp in
dimension 1 to 5 for a Hessian, learning rate, initial state and range of
iterations that you choose, and computes its full Lyapunov spectrum and
Kaplan-Yorke dimension over that range. Without options it uses the setting we
use in the paper for each dimension. `explore/explore_adam_orbit.py` does the
same for the autonomous Adam map, with the momentum beta1 as a further option.

```bash
.venv/bin/python explore/explore_orbit.py --d 3 --h 1.06e-6 --start 100000 --end 1100000
.venv/bin/python explore/explore_adam_orbit.py --d 3 --h 1.92e-6 --beta1 0.01
```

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
