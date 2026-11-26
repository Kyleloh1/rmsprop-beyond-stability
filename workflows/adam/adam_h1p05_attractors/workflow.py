"""Supplementary Figure SM15: autonomous-Adam orbit clouds at h = 1.05e-6.

Paper
-----
Supplement Figure SM15 of the submitted manuscript (Figure S12 of the
2026-09-30 version), label ``fig:supp-adam_fixed_h1p05_beta1_attractors``, asset ``Adam/adam_fixed_h1p05_beta1_attractors.pdf``.
Caption: Spatial projections of autonomous-Adam trajectories at h = 1.05e-6 and
beta1 in {0.00, 0.02, 0.10, 0.30, 0.50, 0.65, 0.70, 0.72, 0.73}. "At
beta1 = 0.73, the trajectory converges to the origin. Markers for the
period-two orbit at beta1 = 0.72 and the origin at beta1 = 0.73 are enlarged
for visibility."
Trajectory lengths (Table SM10): 100,000 discarded G steps, then 50,000 computed;
two consecutive states of every four from the final 50,000 are plotted
(supplement Section SM8.2).

Computation
-----------
A thin call of ``plotting.adam.run_gallery`` (see its docstring): the h = 1.05e-6
orbits of ``workflows/adam/adam_gallery`` (autonomous Adam G_{beta1}, A = A_sym,
beta2 = 0.98, eps = 1e-7), drawn as X1-X2 clouds of the final 50,000 G steps with
the states at G steps 0, 1, 4, 5, 8, 9, ... (every fourth G step of each
parity class) in one colour, in the legacy layout or, with ``PAPER_OPTIONS``,
in the layout of the submitted figure (below).

Verification
------------
config: h, the beta1 list and the plotted stride against the caption values
in reference_values.json; (full runs) the upstream burn / measure / kept.
statistical: per panel, the means and standard deviations of X1 and X2 lie
within 2% of the legacy orbit's scale and the number of occupied cells of a
200 x 200 grid over the legacy cloud's box is within a factor 1.33 of the
legacy number (``diagnostics.clouds``; skipped for clouds at the origin).
bitwise (decisive): with fp_contract='legacy_clang' (and for a companion
figure) every orbit equals the legacy orbit (content SHA-256).

Rounding-sensitive panel: at h = 1.05e-6, beta1 = 0 the FMA-free orbit from the
caption's start settles on a different coexisting attractor than the published
(legacy) orbit (occupancy ratio 1.75); that occupancy check is a warn, and the
companion figure (fp_contract='legacy_clang') reproduces the published orbit bit
for bit (decisive).

Submitted figure
----------------
``PAPER_OPTIONS`` draw the submitted asset, which
a_current_draft_paper/reports/figure_fixes_2026-11-18/sm16/render_sm16.py (private
project) drew in matplotlib: fp_contract='legacy_clang' (the published orbits);
an 8.2907 x 5.8724 in figure that is the whole page (``page_frame_in=0.1``),
596.93 x 422.82 pt; STIX text (12.77 pt) printing at 9 pt at the design width
420.73 pt (0.95 x 6.151 in); the subplot grid fitted by that script; math-text
tick labels; titles with two decimals; the beta1 = 0.72 panel in units of 1e-4
(labels "X_1 (10^-4)", "X_2 (10^-4)", limits padded by 20% of the data span,
ticks -1, 0, 1 and -5, 0, 5); y ticks -0.4, 0, 0.4 on the beta1 = 0.10 panel;
enlarged markers (radius 2.3 pt, RGB (0, 0.32, 0.55)) at the first two stored
states of the beta1 = 0.72 period-two orbit and at the origin of beta1 = 0.73,
with the label "origin" at the common text size. Full runs check that the
marked orbits are what the markers show (``plotting.adam.marker_checks``).

Arithmetic
----------
fp_contract='off' (default) plots the FMA-free reference arithmetic;
fp_contract='legacy_clang' plots the orbits recomputed with the fused
multiply-adds of the legacy clang build, which regenerates the published
panels exactly and exists only for that purpose.

Inputs
------
outputs/adam_gallery/<version>/data/adam_gallery.npz (or adam_gallery_legacy_clang.npz).

Outputs
-------
figures/adam_fixed_h1p05_beta1_attractors.pdf
figures/adam_fixed_h1p05_beta1_attractors_legacy_clang.pdf   companion (fp_contract='legacy_clang')

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_adam_atlas_gallery.py, gallery(g, 1.05e-6, [0,.02,.10,.30,.50,.65,.70,.72,.73], 'adam_fixed_h1p05_beta1_attractors_A_sym.pdf').

Evidence: REPRODUCIBLE_FLOATING_POINT (floating-point orbits; post-transient
orbit clouds, not validated attractors).
"""

from dataclasses import dataclass

from rmsprop_dynamics.model.adam import adam_sym_spec
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.plotting.adam import GalleryFigureOptions, run_gallery
from rmsprop_dynamics.workflow import WorkflowContext, model_binding

WORKFLOW_ID = "adam_h1p05_attractors"
TITLE = "Figure SM15: Adam orbit clouds at h = 1.05e-6, beta1 = 0 ... 0.73"
REQUIRES = ("adam_gallery",)
PAPER_FIGURES = {"adam_fixed_h1p05_beta1_attractors.pdf": "Adam/adam_fixed_h1p05_beta1_attractors.pdf",
                 "adam_fixed_h1p05_beta1_attractors_legacy_clang.pdf": "Adam/adam_fixed_h1p05_beta1_attractors.pdf"}
# Options of the submitted manuscript's version (``reproduce.py run``).
# design_width_pt is the printed width the figure was laid out for; see plotting.paper.
PAPER_OPTIONS = dict(style="paper", design_width_pt=420.73, fp_contract="legacy_clang", companion_figure=False,
                     width=8.2907, row_height=1.95748,
                     margins=(.100074, .972661, .098560, .948914, .401888, .694870), math_text=True,
                     title_format=".2f", origin_panels=(0.73,), period_two_panels=(0.72,),
                     scaled_panels=((0.72, 1e-4),),
                     panel_ticks=((0.1, (), (-0.4, 0.0, 0.4)), (0.72, (-1.0, 0.0, 1.0), (-5.0, 0.0, 5.0))),
                     page_frame_in=0.1)
CAPTION = "manuscript supplement.tex, caption of Figure SM15 (fig:supp-adam_fixed_h1p05_beta1_attractors)"


@dataclass(frozen=True)
class Options(GalleryFigureOptions):
    """Options of the Figure SM15 workflow (all other fields: plotting.adam.GalleryFigureOptions).

    Fields
    ------
    h       learning rate of the panels (1.05e-6)
    beta1s  momenta in reading order (0.0, 0.02, 0.1, 0.3, 0.5, 0.65, 0.7, 0.72, 0.73)
    companion_figure  also draw the legacy_clang companion figure (True here)
    """

    h: float = 1.05e-06
    beta1s: tuple = (0.0, 0.02, 0.1, 0.3, 0.5, 0.65, 0.7, 0.72, 0.73)
    companion_figure: bool = True


def run(options=None):
    """Draw Figure SM15 and verify its panels (module docstring).

    Inputs
    ------
    options : Options (default Options())

    Outputs
    -------
    workflow.WorkflowResult.
    """
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options)
    model = load_exact_model(ctx.exact_model_path())
    run_gallery(ctx, options, "adam_fixed_h1p05_beta1_attractors.pdf", ctx.reference(), CAPTION)
    return ctx.finish(model_binding(adam_sym_spec(model), model))
