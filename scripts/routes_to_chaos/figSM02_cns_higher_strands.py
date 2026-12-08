"""Figure SM2: circles from the torus doublings of C_NS at h = 1.001845e-6.

Plots four saved Fourier parameterizations after checking their component exchange under G on a shifted
grid; each component is invariant under P = G^2.
"""


from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.verification import check_bound
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = 'figSM02_cns_higher_strands'
TITLE = 'Figure SM2, circles from the torus doublings of C_NS'
INPUTS = (
    "inputs/saved/model/exact_model.json",
    "inputs/saved/routes_to_chaos/CNS_x16_h1001845_4096_refinement.npz",
    "inputs/saved/routes_to_chaos/CNS_x32_h1001845_6144.npz",
    "inputs/saved/routes_to_chaos/CNS_x4_x8_h1001845_invariance.npz",
)
OUTPUTS = (
    "outputs/figSM02_cns_higher_strands/figures/cns_higher_strands.pdf",
)
PAPER_FIGURES = {'cns_higher_strands.pdf': 'Second-crossing/cns_additional_doubling.pdf'}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Printed style and width of Figure SM2; the circles and the magnified box are fixed in the script."""

    style: str = "paper"
    design_width_pt: float = 468.0


SAVED = "routes_to_chaos/"

def run(options=None):
    """Check the saved circles q = 4, 8, 16, 32 and draw Figure SM2: each component K1 and a common close-up of it.

    The check evaluates G(K1(t)) - K2(t + omega) and its partner on a grid shifted by 0.27 of a node
    spacing, and bounds the maximum.
    """
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle
    from rmsprop_dynamics.circles.fourier import resample, spectral_shift
    from rmsprop_dynamics.model.maps import rmsprop_step

    ctx = ScriptContext(__file__, SCRIPT_ID, options or Options(), INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = model_spec(model)
    h = 1.001845e-6
    records = (
        (4, "CNS_x4_x8_h1001845_invariance.npz", "x4_"),
        (8, "CNS_x4_x8_h1001845_invariance.npz", "x8_"),
        (16, "CNS_x16_h1001845_4096_refinement.npz", ""),
        (32, "CNS_x32_h1001845_6144.npz", ""),
    )
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
                         "axes.labelsize": 10, "axes.titlesize": 10, "pdf.fonttype": 42,
                         "path.simplify": True, "path.simplify_threshold": 0.02})
    fig, axes = plt.subplots(4, 2, figsize=(6.5, 5.6), gridspec_kw={"width_ratios": [1, 1.12]})
    colors = ["#00689D", "#B74600", "#007853", "#63458F"]
    box = (0.205, -0.373, 0.010, 0.022)
    for (ax, zoom), (q, filename, prefix), color in zip(axes, records, colors):
        with np.load(ctx.saved(SAVED + filename)) as data:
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
