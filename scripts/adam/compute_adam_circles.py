"""Figure 15 data: autonomous-Adam circles continued in beta1 from the RMSProp circle pairs.

The circle pairs h0p7809 and h0p6303 of compute_primary_circles are lifted to Adam at beta1 = 0 by
Ktilde_1(theta) = (X_1(theta), A X_2(theta - omega), W_1(theta)), delta = 2 omega, on 49 nodes, and
continued by secant pseudo-arclength steps (Newton at beta1 = 0, bootstrap at 0.005, initial step 0.01,
growth 1.2, halving on failure) until the X amplitude of a node falls below 1e-6. On the h0p7809 branch the
Figure 15 circles at beta1 = 0.01 and 0.02 are solved by Newton from interpolated nodes.
"""

from dataclasses import dataclass, replace

import numpy as np

from rmsprop_dynamics.circles.adam_circle import (STOP_COLLAPSE, AdamContinuationOptions, continue_adam_circle,
                                              correct_at_beta1, grid, interpolate, invariance_defect,
                                              lift_rmsprop_pair)
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.checkpoints import load_circle_pair
from rmsprop_dynamics.model.adam import adam_step, adam_spec
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.verification import check_bound, check_equal, check_rounds_to, check_true, info
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "compute_adam_circles"
TITLE = "Autonomous-Adam circle continuations in beta1 (Figure 15 data)"
INPUTS = (
    "inputs/saved/model/exact_model.json",
    "outputs/compute_primary_circles/data/h0p6303.npz",
    "outputs/compute_primary_circles/data/h0p7809.npz",
)
OUTPUTS = (
    "outputs/compute_adam_circles/data/adam_branch_h0p6303.npz",
    "outputs/compute_adam_circles/data/adam_branch_h0p7809.npz",
    "outputs/compute_adam_circles/data/adam_circles.json",
    "outputs/compute_adam_circles/data/adam_small_momentum.npz",
)
PAPER_FIGURES = {}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of the Adam circle continuation: which circles to continue, how, and the bounds of the checks."""

    branches: tuple = ("h0p7809", "h0p6303")  # circle pairs of compute_primary_circles to lift and continue
    continuation: AdamContinuationOptions = AdamContinuationOptions()
    # binary64 1-beta2 of the map: 'runtime' computes 1.0 - 0.98 in binary64, 'literal' uses 0.02.
    one_minus_beta2: str = "runtime"
    small_branch: str = "h0p7809"  # branch of the Figure 15 circles
    small_beta1: tuple = (0.01, 0.02)  # momenta of the Figure 15 circles
    residual_bound: float = 2e-11  # node invariance residual bound (the Newton tolerance)
    defect_bound: float = 1e-8  # node off-grid P defect bound
    lift_bound: float = 1e-8  # bound on the lifted-seed residual and on the lift identity
    quick_cocycle_steps: int = 0  # cocycle steps in quick mode (0 skips the cocycle diagnostic)

    def __post_init__(self):
        """Check the branch names, the choice of 1 - beta2, the momenta of Figure 15 and the signs of the bounds."""
        super().__post_init__()
        require(len(self.branches) >= 1 and self.small_branch in self.branches, "rmsprop_dynamics:compute_adam_circles:BadBranch",
                f"small_branch {self.small_branch!r} must be one of {self.branches}")
        require(self.one_minus_beta2 in ("runtime", "literal"), "rmsprop_dynamics:compute_adam_circles:BadOneMinusBeta",
                f"one_minus_beta2={self.one_minus_beta2!r}")
        require(all(0 < b < 1 for b in self.small_beta1), "rmsprop_dynamics:compute_adam_circles:BadBeta1",
                f"small_beta1={self.small_beta1}")
        require(min(self.residual_bound, self.defect_bound, self.lift_bound) > 0
                and self.quick_cocycle_steps >= 0, "rmsprop_dynamics:compute_adam_circles:BadBound", "bounds must be positive")


def _quick(options):
    """Return the options with the cocycle (normal exponent) computation shortened or left out in a quick run.

    With ``quick_cocycle_steps`` = 0 the exponents are not computed. Options of a full run, or with
    a continuation setting other than the default, are returned unchanged.
    """
    if options.quick and options.continuation == AdamContinuationOptions():
        steps = options.quick_cocycle_steps
        options = replace(options, continuation=replace(options.continuation, diagnostics=steps > 0,
                                                        cocycle_steps=max(steps, 1)))
    return options


def run(options=None):
    """Lift the RMSProp circle pairs to Adam, continue them in beta1, solve the circles of Figure 15 and check them.

    For each learning rate the lifted circle is checked against the Adam map at beta1 = 0 and
    continued until its X amplitude is small. Every node is checked by its invariance residual and
    by the defect of P = G_beta1^2 between the grid points. Writes the branches, the circles at
    beta1 = 0.01 and 0.02, and a JSON record of the nodes.
    """
    options = _quick(options or Options())
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = adam_spec(model, options.one_minus_beta2)
    printed = ctx.reference()["printed"]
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
        ctx.check(check_rounds_to(f"{stem} learning rate", pair.h, printed["sm8_h"][stem], printed["sm8_h_source"]),
                  check_bound(f"{stem} lifted-seed invariance defect at beta1=0", seed_residual,
                              "lift of Section 9.1", upper=options.lift_bound,
                              note="max |P_0(Kt(theta_j)) - Kt(theta_j + 2 omega)| on the grid"),
                  check_bound(f"{stem} lift identity G_0(Kt1) = Kt2(.+omega)", identity, "Section 9.1 display",
                              upper=options.lift_bound),
                  check_bound(f"{stem} max node invariance defect", branch.residual,
                              "Newton tolerance of the continuation", upper=options.residual_bound),
                  check_bound(f"{stem} max off-grid P defect", max(n["offgrid_P_defect"] for n in branch.nodes),
                              "off-grid accuracy of the 49-node circles", upper=options.defect_bound),
                  check_true(f"{stem} ended by a stop rule (converged, not a solver failure)", branch.converged,
                             "AdamCircleBranch.converged", mode="exact"),
                  check_equal(f"{stem} stop rule", branch.stop, STOP_COLLAPSE,
                              "Section 9.1 (the circle shrinks toward a period-two orbit)", mode="exact"))
    small = branches[options.small_branch]
    arrays = dict(h=np.float64(small.h), K0=small.k[0], delta0=np.float64(small.delta[0]))
    for target in options.small_beta1:
        result, item = correct_at_beta1(small, target, spec, cont)
        record["small_momentum"].append(item)
        tag = f"{int(round(target * 100)):03d}"
        arrays[f"K{tag}"] = result.k
        arrays[f"delta{tag}"] = np.float64(result.delta)
        ctx.check(check_true(f"beta1={target:g} correction converged", result.converged, "Figure 15",
                             mode="exact", note=f"{result.iterations} Newton steps"),
                  check_bound(f"beta1={target:g} invariance defect", item["newton_residual_max"],
                              "Newton tolerance of the continuation", upper=options.residual_bound),
                  check_bound(f"beta1={target:g} off-grid P defect", item["offgrid_P_defect"],
                              "off-grid accuracy of the 49-node circles", upper=options.defect_bound))
    ctx.save_npz("adam_small_momentum.npz", **arrays)
    main = branches[options.small_branch]
    ctx.check(check_rounds_to("Figure 15 caption h", main.h, printed["fig15_h"], printed["source"]),
              check_rounds_to("Figure 16 caption h", main.h, printed["fig16_h"], printed["source"]))
    for stem, text in zip(("h0p6303", "h0p7809"), printed["figSM10_h"]):
        if stem in branches:
            ctx.check(check_rounds_to(f"Figure SM10 caption h ({stem})", branches[stem].h, text, printed["source"]))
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
    """Return K(theta_j + omega) on the grid from the grid values ``k`` (M, 9) of K, by trigonometric interpolation."""
    return interpolate(k, grid(k.shape[0]) + omega)
