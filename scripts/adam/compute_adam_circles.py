"""Figure 15 data: autonomous-Adam circles continued in beta1 from the RMSProp circle pairs.

The A_sym circle pairs A-0055 and A-0011 of compute_primary_circles are lifted to Adam at beta1 = 0 by
Ktilde_1(theta) = (X_1(theta), A_sym X_2(theta - omega), W_1(theta)), delta = 2 omega, on 49 nodes, and
continued by secant pseudo-arclength steps (Newton at beta1 = 0, bootstrap at 0.005, initial step 0.01,
growth 1.2, halving on failure) until the X amplitude of a node falls below 1e-6. On the A-0055 branch the
Figure 15 circles at beta1 = 0.01 and 0.02 are solved by Newton from interpolated nodes. The saved reference
branches were computed under A_old, which differs from A_sym by about 1e-16 relative, and are matched to 1e-8.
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

WORKFLOW_ID = "compute_adam_circles"
TITLE = "Autonomous-Adam circle continuations in beta1 (Figure 15 data)"
INPUTS = (
    "inputs/saved/model/exact_model.json",
    "outputs/compute_primary_circles/data/A_0011.npz",
    "outputs/compute_primary_circles/data/A_0055.npz",
)
OUTPUTS = (
    "outputs/compute_adam_circles/data/adam_branch_A_0011.npz",
    "outputs/compute_adam_circles/data/adam_branch_A_0055.npz",
    "outputs/compute_adam_circles/data/adam_circles.json",
    "outputs/compute_adam_circles/data/adam_small_momentum.npz",
)
PAPER_FIGURES = {}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Adam circle workflow."""

    branches: tuple = ("A_0055", "A_0011")  # circle pairs of compute_primary_circles to lift and continue
    continuation: AdamContinuationOptions = AdamContinuationOptions()
    # binary64 1-beta2 of the map: 'runtime' computes 1.0-0.98 as the saved runs did, 'literal' uses 0.02.
    one_minus_beta2: str = "runtime"
    small_branch: str = "A_0055"  # branch of the Figure 15 circles
    small_beta1: tuple = (0.01, 0.02)  # momenta of the Figure 15 circles
    residual_bound: float = 2e-11  # node invariance residual bound (the Newton tolerance)
    defect_bound: float = 1e-8  # node off-grid P defect bound
    lift_bound: float = 1e-8  # bound on the lifted-seed residual and on the lift identity
    legacy_atol: float = 1e-8  # tolerance of beta1, delta, rms amplitude and endpoints vs the saved branches
    exponent_atol: float = 1e-6  # tolerance of the nearest normal cocycle exponent vs the saved branches
    defect_rtol: float = 0.01  # relative tolerance of the off-grid defects vs the saved values
    quick_cocycle_steps: int = 0  # cocycle steps in quick mode (0 skips the cocycle diagnostic)

    def __post_init__(self):
        super().__post_init__()
        require(len(self.branches) >= 1 and self.small_branch in self.branches, "rmsprop_dynamics:compute_adam_circles:BadBranch",
                f"small_branch {self.small_branch!r} must be one of {self.branches}")
        require(self.one_minus_beta2 in ("runtime", "literal"), "rmsprop_dynamics:compute_adam_circles:BadOneMinusBeta",
                f"one_minus_beta2={self.one_minus_beta2!r}")
        require(all(0 < b < 1 for b in self.small_beta1), "rmsprop_dynamics:compute_adam_circles:BadBeta1",
                f"small_beta1={self.small_beta1}")
        require(min(self.residual_bound, self.defect_bound, self.lift_bound, self.legacy_atol, self.exponent_atol) > 0
                and self.quick_cocycle_steps >= 0, "rmsprop_dynamics:compute_adam_circles:BadBound", "bounds must be positive")


def _quick(options):
    if options.quick and options.continuation == AdamContinuationOptions():
        steps = options.quick_cocycle_steps
        options = replace(options, continuation=replace(options.continuation, diagnostics=steps > 0,
                                                        cocycle_steps=max(steps, 1)))
    return options


def run(options=None):
    """Lift, continue and check the Adam circles."""
    options = _quick(options or Options())
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = adam_sym_spec(model, options.one_minus_beta2)
    reference = ctx.reference()
    printed = reference["printed"]
    cont = options.continuation
    record = dict(branches={}, small_momentum=[])
    branches = {}
    for stem in options.branches:
        pair = load_circle_pair(ctx.input(f"outputs/compute_primary_circles/data/{stem}.npz"), label=stem)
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
                              f"legacy branch h (record h of {stem}); upstream compute_primary_circles", mode="exact"),
                  check_bound(f"{stem} lifted-seed invariance defect at beta1=0", seed_residual,
                              "lift of Section 9.1", upper=options.lift_bound,
                              note="max |P_0(Kt(theta_j)) - Kt(theta_j + 2 omega)| on the grid"),
                  check_bound(f"{stem} lift identity G_0(Kt1) = Kt2(.+omega)", identity, "Section 9.1 display",
                              upper=options.lift_bound),
                  check_bound(f"{stem} max node invariance defect", branch.residual,
                              "tolerance of the original continuation code", upper=options.residual_bound),
                  check_bound(f"{stem} max off-grid P defect", max(n["offgrid_P_defect"] for n in branch.nodes),
                              "assertion of the original plotting script", upper=options.defect_bound),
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
        ctx.check(check_true(f"beta1={target:g} correction converged", result.converged, "original plotting script",
                             mode="exact", note=f"{result.iterations} Newton steps"),
                  check_bound(f"beta1={target:g} invariance defect", item["newton_residual_max"],
                              "tolerance of the original continuation code", upper=options.residual_bound),
                  check_bound(f"beta1={target:g} off-grid P defect", item["offgrid_P_defect"],
                              "assertion of the original plotting script", upper=options.defect_bound))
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
