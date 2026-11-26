"""Shared: autonomous-Adam circle continuations in beta1, recomputed under A_sym (Section 9).

Paper
-----
Data of Figure 15 (``fig:adam-small-circle``: the circle at beta1 = 0 and its
continuations at beta1 = 0.01, 0.02, h = 7.80889203e-7), Figure 16
(``fig:adam-continued-circles-visible``: the circle "shrinking toward a
period-two orbit near beta1 ~ 0.21550"), supplement Figure SM10
(``fig:adam-extra-continuation``) and supplement Table SM9
(``tab:adam-last-circles``). In the 2026-09-30 manuscript these were Figures
15, 17 and S11.

Two continuations are computed from the same lifted seeds:

* the secant continuation of the 2026-09-30 version (``circles.adam_circle``;
  data of Fig. 15 and of the v1 figures), which stops at the legacy amplitude
  threshold 1e-6 near beta1 = 0.21509 and 0.09148;
* the tangent-predictor pseudo-arclength continuation of the submitted version
  (``circles.adam_palc``; data of Figs. 16 and SM10 and Table SM9), which stops
  near the period-two orbit at beta1 = 0.21550406 and 0.08591319.

Owner model decision
--------------------
The legacy nodes and the beta1 = 0 panel of the 2026-09-30 Figure 15 were
computed from an A_old seed whose momentum was lifted with the A_old matrix
(legacy read_seed) and continued under A_old. Here every node is solved under
A_sym, starting from the A_sym RMSProp pairs A-0011 and A-0055 corrected by the
upstream workflow ``primary_circles`` and lifted with A_sym. The source run of the
submitted figures (investigations/full_palc_reproduction_2026-10-07) started
its A_sym continuation from the legacy beta1 = 0 nodes; this workflow starts it
from its own A_sym node 0 and reproduces that run (checked).

Computation
-----------
1. Load data/A_0055.npz and data/A_0011.npz of ``primary_circles`` (circle-pair
   contract: K1, K2, omega, h).
2. Lift (``circles.adam_circle.lift_rmsprop_pair``, M = 49):
   Ktilde_1(theta) = (X_1(theta), A_sym X_2(theta - omega), W_1(theta)), delta = 2 omega.
3. Secant continuation (``continue_adam_circle``) with the legacy controls:
   Newton at beta1 = 0, bootstrap at 0.005, pseudo-arclength steps (initial
   0.01, growth 1.2, halving on failure) until the X amplitude of a node falls
   below 1e-6.
4. On the A-0055 branch, ``correct_at_beta1`` at beta1 = 0.01 and 0.02
   (linear interpolation between neighbouring nodes, Newton with node 0 as the
   phase reference).
5. Tangent-predictor continuation (``circles.adam_palc.continue_adam_palc``,
   ``palc_branches``): node 0 of each secant branch is resampled to the PALC
   grid (49 nodes for A-0011, 97 for A-0055), corrected at beta1 = 0 and
   continued with the quality and continuity gates of the module docstring
   until the spatial amplitude falls below 2e-6. Where the path crosses the
   beta1 of a secant-branch node, the circle is solved at that beta1 (the
   "matched" circles drawn in Figs. 16 and SM10).

Checks
------
Secant branches: exact: the node counts 15 (A-0055) and 8 (A-0011) of the
legacy branches, the branch ended by a stop rule (``converged``: not a
Newton/PALC failure) and that stop rule is the amplitude collapse; rounds_to:
endpoint beta1 0.21509 (2026-09-30 manuscript, not printed in the submitted
one) and the caption learning rates; tolerance: endpoints, per-node beta1,
delta and spatial rms amplitude versus the legacy A_old-computed branches
(1e-8; A_sym and A_old differ by about 1e-16 relative) and nearest normal
cocycle exponents (1e-6); bound: every node residual < 2e-11, every off-grid P
defect < 1e-8, lift consistency < 1e-8.
PALC branches, against the source run of the submitted figures: exact: the
stop rule is the near-period-two amplitude stop, the numbers of accepted points
(76, 120) and of rejected trials (21, 21), the crossed node indices; tolerance:
last beta1 (1e-9), last spatial amplitude (relative 1e-3), phase-invariant
geometry and delta of the start, last and plotted matched circles (1e-8);
bound: finite-difference check of the Jacobian (< 1e-6) and initial tangent
solve (< 1e-7), matched circles converged with off-grid P defect < 1e-10.

Inputs
------
inputs/frozen/model/exact_model.json; outputs/primary_circles/<version>/data/A_0011.npz, A_0055.npz.

Outputs
-------
data/adam_branch_A_0055.npz, data/adam_branch_A_0011.npz
    h, K (n, 49, 9), delta (n,), beta1 (n,), seed_K (49, 9), seed_delta
data/adam_small_momentum.npz
    h, K0, delta0 (node 0), K001, delta001, K002, delta002 (legacy key names)
data/adam_palc_A_0011.npz, data/adam_palc_A_0055.npz
    h, K (n, M, 9), delta (n,), beta1 (n,), matched_index, matched_beta1,
    matched_K (m, M, 9), matched_delta (``AdamPalcBranch.to_arrays``)
data/adam_circles.json   per-node diagnostics, stop records, lift, small-momentum and PALC records

Legacy source
-------------
RMSProp-Dynamics/remaining-experiments/adam/numerical/scripts/continue_adam_circles.py
(outputs adam_circle_continuation*.npz/csv/summary.json),
investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_adam_circles.py and
investigations/full_palc_reproduction_2026-10-07/code/adam_full.py (PALC source run).

Evidence: REPRODUCIBLE_FLOATING_POINT (collocation Newton, sampled defects and
finite cocycle exponents; the stops near the period-two orbit are numerical
stop rules, not a proof that the family ends or that it meets the period-two orbit).
"""

from dataclasses import dataclass, replace

import numpy as np

from rmsprop_dynamics.circles.adam_circle import (STOP_COLLAPSE, AdamContinuationOptions, continue_adam_circle,
                                              correct_at_beta1, geometry_summary, grid, interpolate,
                                              invariance_defect, lift_rmsprop_pair, rms_amplitude_x)
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.checkpoints import load_circle_pair
from rmsprop_dynamics.model.adam import adam_step, adam_sym_spec
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.verification import check_bound, check_close, check_equal, check_rounds_to, check_true, info
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "adam_circles"
TITLE = "Autonomous-Adam circle continuations in beta1 (Figs. 15, 16, SM10 data)"
REQUIRES = ("primary_circles",)
PAPER_FIGURES = {}
# Options of the submitted manuscript's version (``reproduce.py run``).
# design_width_pt is the printed width the figure was laid out for; see plotting.paper.
PAPER_OPTIONS = {}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Adam circle workflow.

    Fields
    ------
    branches          upstream circle-pair stems to lift and continue (("A_0055", "A_0011"))
    continuation      AdamContinuationOptions (legacy defaults)
    one_minus_beta2   binary64 1-beta2 of the Adam map: 'runtime' (1.0-0.98, the value of
                      continue_adam_circles.py; default) or 'literal' (0.02)
    small_branch      branch used for the Figure 15 circles ("A_0055")
    small_beta1       momenta of the Figure 15 corrections ((0.01, 0.02))
    residual_bound    per-node invariance residual bound (2e-11, the Newton tolerance)
    defect_bound      per-node off-grid P defect bound (1e-8, the legacy plot assertion)
    lift_bound        bound of the lifted-seed residual and of the lift identity (1e-8)
    legacy_atol       tolerance of beta1, delta, rms amplitude and endpoints vs legacy (1e-8)
    exponent_atol     tolerance of the nearest normal cocycle exponent vs legacy (1e-6)
    defect_rtol       relative tolerance of off-grid defects vs the legacy receipt (0.01)
    quick_cocycle_steps  cocycle steps in quick mode (0 = no cocycle diagnostic)
    """

    branches: tuple = ("A_0055", "A_0011")
    continuation: AdamContinuationOptions = AdamContinuationOptions()
    one_minus_beta2: str = "runtime"
    small_branch: str = "A_0055"
    small_beta1: tuple = (0.01, 0.02)
    residual_bound: float = 2e-11
    defect_bound: float = 1e-8
    lift_bound: float = 1e-8
    legacy_atol: float = 1e-8
    exponent_atol: float = 1e-6
    defect_rtol: float = 0.01
    quick_cocycle_steps: int = 0

    def __post_init__(self):
        super().__post_init__()
        require(len(self.branches) >= 1 and self.small_branch in self.branches, "rmsprop_dynamics:adam_circles:BadBranch",
                f"small_branch {self.small_branch!r} must be one of {self.branches}")
        require(self.one_minus_beta2 in ("runtime", "literal"), "rmsprop_dynamics:adam_circles:BadOneMinusBeta",
                f"one_minus_beta2={self.one_minus_beta2!r}")
        require(all(0 < b < 1 for b in self.small_beta1), "rmsprop_dynamics:adam_circles:BadBeta1",
                f"small_beta1={self.small_beta1}")
        require(min(self.residual_bound, self.defect_bound, self.lift_bound, self.legacy_atol, self.exponent_atol) > 0
                and self.quick_cocycle_steps >= 0, "rmsprop_dynamics:adam_circles:BadBound", "bounds must be positive")


def _quick(options):
    if options.quick and options.continuation == AdamContinuationOptions():
        steps = options.quick_cocycle_steps
        options = replace(options, continuation=replace(options.continuation, diagnostics=steps > 0,
                                                        cocycle_steps=max(steps, 1)))
    return options


def run(options=None):
    """Lift, continue and verify the Adam circles (module docstring)."""
    options = _quick(options or Options())
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options)
    model = load_exact_model(ctx.exact_model_path())
    spec = adam_sym_spec(model, options.one_minus_beta2)
    reference = ctx.reference()
    printed = reference["printed"]
    upstream = ctx.upstream("primary_circles") / "data"
    cont = options.continuation
    record = dict(branches={}, small_momentum=[])
    branches = {}
    for stem in options.branches:
        pair = load_circle_pair(upstream / f"{stem}.npz", label=stem)
        seed = lift_rmsprop_pair(pair, spec, cont.nodes)
        seed_residual = invariance_defect(seed.k, seed.delta, 0.0, pair.h, spec)
        identity = float(np.max(np.abs(adam_step(seed.k, pair.h, 0.0, spec) - _shifted(seed.k2, pair.omega))))
        branch = continue_adam_circle(seed, spec, cont)
        branches[stem] = branch
        ctx.save_npz(f"adam_branch_{stem}.npz", **branch.to_arrays(), seed_K=seed.k, seed_delta=np.float64(seed.delta))
        record["branches"][stem] = dict(h=pair.h, omega=pair.omega, upstream_sha256=pair.source_sha256,
                                        upstream_nodes=pair.nodes, seed_residual=seed_residual,
                                        lift_identity_defect=identity, stop=branch.stop, converged=branch.converged,
                                        breakdown=branch.breakdown, nodes=list(branch.nodes))
        legacy = reference[stem]
        source = legacy["source"]
        ctx.check(check_equal(f"{stem} learning rate", pair.h, legacy["h"],
                              f"legacy branch h (record h of {stem}); upstream primary_circles", mode="exact"),
                  check_bound(f"{stem} lifted-seed invariance defect at beta1=0", seed_residual,
                              "lift of main.tex Section 9.1", upper=options.lift_bound,
                              note="max |P_0(Kt(theta_j)) - Kt(theta_j + 2 omega)| on the grid"),
                  check_bound(f"{stem} lift identity G_0(Kt1) = Kt2(.+omega)", identity, "main.tex Section 9.1 display",
                              upper=options.lift_bound),
                  check_bound(f"{stem} max node invariance defect", branch.residual,
                              "continue_adam_circles.py TOL", upper=options.residual_bound),
                  check_bound(f"{stem} max off-grid P defect", max(n["offgrid_P_defect"] for n in branch.nodes),
                              "plot_asym_adam_circles.py assertion", upper=options.defect_bound),
                  check_true(f"{stem} ended by a stop rule (converged, not a solver failure)", branch.converged,
                             "AdamCircleBranch.converged", mode="exact"),
                  check_equal(f"{stem} stop rule", branch.stop, STOP_COLLAPSE, "legacy summary breakdown reason",
                              mode="exact"))
        if options.quick:
            continue
        ctx.check(check_close(f"{stem} max off-grid P defect vs the legacy A_sym recheck",
                              max(n["offgrid_P_defect"] for n in branch.nodes),
                              legacy["legacy_max_A_sym_offgrid_P_defect"], source, rtol=options.defect_rtol,
                              note="the legacy A_old nodes rechecked under A_sym (A_sym_adam_circle_figure.json)"))
        ctx.check(check_equal(f"{stem} node count", branch.count, legacy["node_count"], source, mode="exact"),
                  check_close(f"{stem} endpoint beta1", float(branch.beta1[-1]), legacy["endpoint_beta1"], source,
                              atol=options.legacy_atol))
        if branch.count == legacy["node_count"]:
            ctx.check(check_close(f"{stem} node beta1 vs legacy", branch.beta1, legacy["beta1"], source,
                                  atol=options.legacy_atol),
                      check_close(f"{stem} node delta vs legacy", branch.delta, legacy["delta"], source,
                                  atol=options.legacy_atol),
                      check_close(f"{stem} node rms X amplitude vs legacy", [rms_amplitude_x(k) for k in branch.k],
                                  legacy["rms_X"], source, atol=options.legacy_atol))
            ctx.check(check_equal(f"{stem} Newton steps per node vs legacy",
                                  [n["newton_iterations"] for n in branch.nodes], legacy["newton_iterations"], source,
                                  mode="exact", note="same node sequence and step-size adaptation as the legacy run"),
                      check_close(f"{stem} last non-degenerate beta1 vs legacy", float(branch.beta1[-2]),
                                  legacy["last_nondegenerate_beta1"], source, atol=options.legacy_atol))
            if cont.diagnostics:
                ctx.check(check_close(f"{stem} nearest normal exponent (per P) vs legacy",
                                      [n["nearest_normal_exponent"] for n in branch.nodes],
                                      legacy["nearest_normal_exponent"], source, atol=options.exponent_atol))
    small = branches[options.small_branch]
    arrays = dict(h=np.float64(small.h), K0=small.k[0], delta0=np.float64(small.delta[0]))
    for target in options.small_beta1:
        result, item = correct_at_beta1(small, target, spec, cont)
        record["small_momentum"].append(item)
        tag = f"{int(round(target * 100)):03d}"
        arrays[f"K{tag}"] = result.k
        arrays[f"delta{tag}"] = np.float64(result.delta)
        ctx.check(check_true(f"beta1={target:g} correction converged", result.converged, "plot_asym_adam_circles.py",
                             mode="exact", note=f"{result.iterations} Newton steps"),
                  check_bound(f"beta1={target:g} invariance defect", item["newton_residual_max"],
                              "continue_adam_circles.py TOL", upper=options.residual_bound),
                  check_bound(f"beta1={target:g} off-grid P defect", item["offgrid_P_defect"],
                              "plot_asym_adam_circles.py assertion", upper=options.defect_bound))
        if not options.quick:
            legacy_small = reference["small"][f"K{tag}"]
            summary = geometry_summary(result.k)
            corrections = {c["beta1"]: c for c in reference["small"]["legacy_corrections"]}
            ctx.check(check_close(f"beta1={target:g} geometry (mean, rms per coordinate) vs legacy",
                                  summary["mean"] + summary["rms"], legacy_small["mean"] + legacy_small["rms"],
                                  reference["small"]["source"], atol=options.legacy_atol),
                      check_close(f"beta1={target:g} delta vs legacy", result.delta, legacy_small["delta"],
                                  reference["small"]["source"], atol=options.legacy_atol))
            if target in corrections:
                ctx.check(check_equal(f"beta1={target:g} Newton steps vs legacy", result.iterations,
                                      corrections[target]["newton_iterations"], reference["small"]["corrections_source"],
                                      mode="exact"),
                          check_close(f"beta1={target:g} off-grid P defect vs legacy", item["offgrid_P_defect"],
                                      corrections[target]["offgrid_P_defect"], reference["small"]["corrections_source"],
                                      rtol=options.defect_rtol, note="a property of the 49-node discretization"))
    ctx.save_npz("adam_small_momentum.npz", **arrays)
    ctx.check(check_equal("small-momentum circles: h equals the legacy h", small.h, reference["small"]["h"],
                          reference["small"]["source"], mode="exact"))
    main = branches[options.small_branch]
    ctx.check(check_rounds_to("Figure 15 caption h", main.h, printed["fig15_h"], printed["source"]),
              check_rounds_to("Figure 16 caption h", main.h, printed["fig17_h"], printed["source"]))
    for stem, text in zip(("A_0011", "A_0055"), printed["figS11_h"]):
        if stem in branches:
            ctx.check(check_rounds_to(f"Figure SM10 caption h ({stem})", branches[stem].h, text, printed["source"]))
    if not options.quick:
        ctx.check(check_rounds_to("last computed node beta1", float(main.beta1[-1]), printed["endpoint_beta1"],
                                  printed["source"]))
    ctx.save_json("adam_circles.json", record)
    ctx.note(node_counts={s: b.count for s, b in branches.items()},
             endpoint_beta1={s: float(b.beta1[-1]) for s, b in branches.items()},
             max_node_residual={s: b.residual for s, b in branches.items()},
             max_offgrid_defect={s: max(n["offgrid_P_defect"] for n in b.nodes) for s, b in branches.items()},
             last_node_amplitude_X={s: b.nodes[-1]["amplitude_X"] for s, b in branches.items()},
             small_momentum=record["small_momentum"])
    ctx.check(info("breakdown records", {s: b.breakdown.get("reason") for s, b in branches.items()}))
    return ctx.finish(model_binding(spec, model))


def _shifted(k, omega):
    """Grid values K(theta_j + omega) of grid data K (spectral interpolation)."""
    return interpolate(k, grid(k.shape[0]) + omega)
