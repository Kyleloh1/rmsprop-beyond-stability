"""Figure SM2, higher-strand primary circle components.

Plots four saved Fourier parameterizations at h = 1.001845e-6 after checking the component exchange under G on a shifted grid. Each component is invariant under P = G².
"""


from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.verification import check_bound
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = 'figSM02_cns_higher_strands'
TITLE = 'Figure SM2, higher-strand primary circle components'
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/model/exact_model.json",
    "inputs/frozen/routes_to_chaos/A_sym_CNS_x16_h1001845_4096_refinement.npz",
    "inputs/frozen/routes_to_chaos/A_sym_CNS_x32_h1001845_6144.npz",
    "inputs/frozen/routes_to_chaos/A_sym_CNS_x4_x8_h1001845_invariance.npz",
)
OUTPUTS = (
    "outputs/figSM02_cns_higher_strands/figures/cns_higher_strands.pdf",
)
PAPER_FIGURES = {'cns_higher_strands.pdf': 'Second-crossing/cns_additional_doubling.pdf'}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of this workflow: those of BaseOptions, with style='paper' and design_width_pt = 468.0."""

    style: str = "paper"
    design_width_pt: float = 468.0


FROZEN = "routes_to_chaos/"

def run(options=None):
    """Check the four Fourier centers and draw the common section of the projection."""
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle
    from rmsprop_dynamics.circles.fourier import resample, spectral_shift
    from rmsprop_dynamics.model.maps import rmsprop_step

    ctx = WorkflowContext(__file__, WORKFLOW_ID, options or Options(), INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model)
    h = 1.001845e-6
    records = (
        (4, "A_sym_CNS_x4_x8_h1001845_invariance.npz", "x4_"),
        (8, "A_sym_CNS_x4_x8_h1001845_invariance.npz", "x8_"),
        (16, "A_sym_CNS_x16_h1001845_4096_refinement.npz", ""),
        (32, "A_sym_CNS_x32_h1001845_6144.npz", ""),
    )
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
                         "axes.labelsize": 10, "axes.titlesize": 10, "pdf.fonttype": 42,
                         "path.simplify": True, "path.simplify_threshold": 0.02})
    fig, axes = plt.subplots(4, 2, figsize=(6.5, 5.6), gridspec_kw={"width_ratios": [1, 1.12]})
    colors = ["#00689D", "#B74600", "#007853", "#63458F"]
    box = (0.205, -0.373, 0.010, 0.022)
    for (ax, zoom), (q, filename, prefix), color in zip(axes, records, colors):
        with np.load(ctx.frozen(FROZEN + filename)) as data:
            k1, k2 = (data[prefix + key] for key in ("K1", "K2"))
            omega = float(data[prefix + "omega"])

        offset = 0.27 * 2 * np.pi / len(k1)
        errors = []
        for first, second in ((k1, k2), (k2, k1)):
            actual = rmsprop_step(spectral_shift(first, offset), h, spec)
            expected = spectral_shift(second, offset + omega)
            errors.append(float(np.max(abs(actual - expected))))
        ctx.check(check_bound(f"q={q} maximum exchange defect", max(errors), "Figure SM2",
                              upper=5e-11 if q == 32 else 1e-12))
        points = resample(k1, 131072)
        points = np.vstack([points, points[0]])
        ax.plot(points[:, 0], points[:, 1], lw=0.4, color=color)
        ax.set(xlim=(-0.12, 1.21), ylim=(-0.68, -0.25), ylabel=r"$X_2$",
               xticks=[0, 0.5, 1], yticks=[-0.6, -0.4])
        ax.tick_params(pad=2)
        ax.text(0.98, 0.94, rf"$q={q}$", transform=ax.transAxes, ha="right", va="top", fontsize=10)
        ax.add_patch(Rectangle(box[:2], box[2], box[3], fill=False, ec="0.2", lw=0.8))
        zoom.plot(points[:, 0], points[:, 1], lw=0.45, color=color)
        zoom.set(xlim=(box[0], box[0] + box[2]), ylim=(box[1], box[1] + box[3]),
                 xticks=[0.207, 0.210, 0.213], yticks=[-0.37, -0.36])
        zoom.tick_params(pad=2)
        if q != 32:
            ax.tick_params(labelbottom=False)
            zoom.tick_params(labelbottom=False)
    axes[0, 0].set_title("Circle component")
    axes[0, 1].set_title("Common close-up")
    for ax in axes[-1]:
        ax.set_xlabel(r"$X_1$")
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.085, top=0.945, wspace=0.30, hspace=0.16)
    ctx.save_figure(fig, "cns_higher_strands.pdf", paper_typography=dict(uniform_text=False))
    return ctx.finish(model_binding(spec, model))
