"""Figure 16: small-momentum autonomous-Adam orbit clouds at h = 1.92e-6 (Section 8).

Paper
-----
main.tex, label ``fig:adam-small-chaos``, asset ``Adam/small_momentum_attractors.pdf``.
Caption: start X = (0.3, 0.4, -0.3), M = 0, W = (0.2, 0.2, 0.2); 100,000
discarded iterates, 240,000 further states, every fourth point of the last
50,000. The text prints the leading exponents per Adam step on the separate
8,000-step atlas windows: 0.00155, 0.00331, 0.00637 at beta1 = 0, 0.01, 0.02.

Computation
-----------
Panels: ``plotting.adam.run_gallery`` with the h = 1.92e-6 orbits of
``adam_gallery`` (X1-X2, G steps 0, 4, 8, ... and 1, 5, 9, ...: every fourth
G step of each parity class). Exponents: the atlas rows (h = 1.92e-6,
beta1 = 0, 0.01, 0.02) of ``adam_atlas``, and, as the statistical reference,
64 consecutive 8,000-step windows after the same 12,000-step burn
(``kernels.adam.adam_ftle_windows``; window 0 equals the atlas exponent).

Why a window ensemble
---------------------
An 8,000-step exponent of a chaotic orbit is a single sample of a quantity
that fluctuates from window to window (standard deviation about 1.2e-3 to
1.5e-3 here). The printed values come from the FMA-contracted legacy build;
this FMA-free computation gives other samples (0.00102, 0.00471, 0.00453).
The claim of the text (a positive exponent, i.e. the chaotic class) is
decided by the window mean exceeding the chaos threshold 1e-3 by more than
3 standard errors (statistical), and the printed digits are decided by the
legacy_clang exponents (rounds_to, decisive). The distances of the printed and
recomputed single-window values from the window mean (about 0.1 to 2 window
standard deviations) are recorded as info only: a +-3 std band of one run is
too wide to decide anything (for beta1 = 0 it contains zero). Equality of the
FMA-free exponents with the printed digits is a non-decisive 'rounds_to'
check (warn).

Arithmetic (``fp_contract``)
----------------------------
'off' (default) plots and checks the FMA-free reference arithmetic.
'legacy_clang' uses the orbits and atlas exponents recomputed with the fused
multiply-adds of the legacy clang build: this regenerates the published panels
exactly (checked bit for bit) and gives exactly the printed exponents 0.00155,
0.00331, 0.00637 (decisive rounds_to). With fp_contract='off' the workflow
also draws the companion figure small_momentum_attractors_legacy_clang.pdf and
runs those legacy checks, while the printed-digit checks of the FMA-free
exponents stay non-decisive (warn).

Inputs
------
outputs/adam_gallery/<version>/data/adam_gallery.npz, adam_gallery_legacy_clang.npz;
outputs/adam_atlas/<version>/data/adam_atlas.npz, adam_atlas_legacy_clang.npz;
inputs/frozen/model/exact_model.json.

Outputs
-------
figures/small_momentum_attractors.pdf
figures/small_momentum_attractors_legacy_clang.pdf   companion (fp_contract='legacy_clang')
data/ftle_windows.npz   window exponents (3, 64) per G step and the atlas values

Legacy source
-------------
plot_asym_adam_atlas_gallery.py (gallery(..., [0, .01, .02], 'small_momentum_attractors_A_sym.pdf', 3))
and asym_adam_atlas.cpp (exponents).

Evidence: REPRODUCIBLE_FLOATING_POINT; positive finite-time exponents, not a proof of chaos.
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_supp.errors import require
from rmsprop_supp.kernels.adam import adam_ftle_windows, data_file
from rmsprop_supp.model.adam import adam_sym_spec
from rmsprop_supp.model.spec import load_exact_model
from rmsprop_supp.plotting.adam import GalleryFigureOptions, run_gallery
from rmsprop_supp.verification import (Check, check_bitwise, check_bound, check_equal, check_rounds_to, check_true,
                                       info, rounds_to)
from rmsprop_supp.workflow import WorkflowContext, model_binding

WORKFLOW_ID = "adam_small_momentum_attractors"
TITLE = "Figure 16: small-momentum Adam orbit clouds at h = 1.92e-6 and their exponents"
REQUIRES = ("adam_gallery", "adam_atlas")
PAPER_FIGURES = {}  # the figure was removed from the manuscript; its last asset is in git tag pre-release-2026-11-18
# Options of the submitted manuscript's version (``reproduce.py paper``).
# design_width_pt is the printed width the figure was laid out for; see plotting.paper.
PAPER_OPTIONS = {}  # not in the submitted manuscript
CAPTION = "main.tex caption fig:adam-small-chaos"


@dataclass(frozen=True)
class Options(GalleryFigureOptions):
    """Options of the Figure 16 workflow (other fields: plotting.adam.GalleryFigureOptions).

    Fields
    ------
    h                 learning rate of the panels and exponents (1.92e-6)
    beta1s            momenta of the panels and exponents (0, 0.01, 0.02)
    companion_figure  also draw the legacy_clang companion figure (True here)
    windows, window   exponent ensemble: 64 consecutive windows of 8,000 G steps
    burn              G steps before the first window (12,000, the atlas burn)
    quick_windows, quick_window  ensemble in quick mode (4 windows of 2,000 steps)
    sigmas            standard errors below the window mean kept above the threshold (3)
    chaos_threshold   exponent threshold of the chaotic class (1e-3 per G step)
    """

    h: float = 1.92e-6
    beta1s: tuple = (0.0, 0.01, 0.02)
    companion_figure: bool = True
    windows: int = 64
    window: int = 8000
    burn: int = 12_000
    quick_windows: int = 4
    quick_window: int = 2000
    sigmas: float = 3.0
    chaos_threshold: float = 1e-3

    def __post_init__(self):
        super().__post_init__()
        require(self.windows >= 2 and self.window >= 1 and self.burn >= 0 and self.quick_windows >= 2
                and self.quick_window >= 1, "rmsprop_supp:fig16:BadWindow", "window ensemble sizes")
        require(self.sigmas > 0 and self.chaos_threshold > 0, "rmsprop_supp:fig16:BadBand", "sigmas and threshold > 0")


def run(options=None):
    """Draw Figure 16 and verify the panels and printed exponents (module docstring).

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
    reference = ctx.reference()
    run_gallery(ctx, options, "small_momentum_attractors.pdf", reference, CAPTION)
    atlases = ctx.upstream("adam_atlas") / "data"
    values = _atlas_exponents(atlases / data_file("adam_atlas", options.fp_contract), options)
    count, window = (options.quick_windows, options.quick_window) if options.quick else (options.windows, options.window)
    ensembles = [adam_ftle_windows(model.a, options.h, b, options.burn, window, count) for b in options.beta1s]
    source = reference["printed_ftle_source"]
    if not options.quick:
        require(all(v is not None for v in values), "rmsprop_supp:fig16:MissingCell",
                f"the atlas has no cell at h={options.h} for every panel beta1 {options.beta1s}")
        ctx.check(check_equal("exponent window (burn, window) equals the atlas window", [options.burn, options.window],
                              reference["atlas_window"]["burn_window"], reference["atlas_window"]["source"]))
        for j, beta1 in enumerate(options.beta1s):
            _exponent_checks(ctx, options, reference, beta1, values[j], ensembles[j], reference["printed_ftle"][j],
                             source, j)
    legacy_values = None
    if options.companion_figure and options.fp_contract == "off":
        legacy_values = _atlas_exponents(atlases / data_file("adam_atlas", "legacy_clang"), options)
        if not options.quick:
            for j, beta1 in enumerate(options.beta1s):
                ctx.check(*_legacy_exponent_checks(reference, beta1, legacy_values[j], reference["printed_ftle"][j],
                                                   source, "companion "))
    ctx.save_npz("ftle_windows.npz", windows=np.array(ensembles), beta1=np.array(options.beta1s),
                 atlas_ftle=np.array([np.nan if v is None else v for v in values]))
    ctx.note(atlas_ftle=values, legacy_clang_atlas_ftle=legacy_values,
             window_mean=[float(np.mean(w)) for w in ensembles],
             window_std=[float(np.std(w, ddof=1)) for w in ensembles])
    return ctx.finish(model_binding(adam_sym_spec(model), model))


def _exponent_checks(ctx, options, reference, beta1, value, windows, printed, source, j):
    mean = float(np.mean(windows))
    std = float(np.std(windows, ddof=1))
    standard_error = std / np.sqrt(windows.size)
    if options.fp_contract == "off":
        fma_free = reference["fma_free_atlas_cells"][f"{beta1:g}"]
        ctx.check(
            check_true(f"beta1={beta1:g}: window 0 equals the atlas exponent", windows[0] == value,
                       "same computation (atlas burn and window, FMA-free)", mode="exact"),
            Check(f"beta1={beta1:g}: atlas exponent rounds to printed", value, printed, source, "rounds_to", None,
                  "pass" if rounds_to(value, printed) else "warn",
                  "non-decisive: the printed value is one sample from the FMA-contracted legacy build; decided by "
                  "the legacy_clang rounds_to check and the window-mean check"),
            check_bitwise(f"beta1={beta1:g}: atlas exponent equals the FMA-free rebuild", repr(value), repr(fma_free),
                          reference["fma_free_source"], decisive=False, note="platform-dependent (libm log)"))
    else:
        ctx.check(*_legacy_exponent_checks(reference, beta1, value, printed, source, ""))
    ctx.check(
        info(f"beta1={beta1:g}: printed exponent distance from the window mean (window std)",
             abs(float(printed) - mean) / std, note=f"mean {mean:.5f}, std {std:.5f}, {windows.size} windows"),
        info(f"beta1={beta1:g}: atlas exponent distance from the window mean (window std)", abs(value - mean) / std),
        check_bound(f"beta1={beta1:g}: window mean - {options.sigmas:g} s.e. above the chaos threshold",
                    mean - options.sigmas * standard_error, "main.tex eq. two-parameter-classification",
                    lower=options.chaos_threshold, mode="statistical",
                    note=f"FMA-free {windows.size}-window mean {mean:.5f} (s.e. {standard_error:.5f})"))


def _legacy_exponent_checks(reference, beta1, value, printed, source, label):
    """Decisive checks of a legacy_clang atlas exponent: printed digits and the legacy atlas row."""
    return (check_rounds_to(f"{label}beta1={beta1:g}: legacy_clang atlas exponent rounds to printed", value, printed,
                            source),
            check_equal(f"{label}beta1={beta1:g}: legacy_clang atlas exponent equals the legacy atlas row", value,
                        reference["legacy_atlas_cells"][f"{beta1:g}"]["ftle"], reference["legacy_atlas_source"],
                        mode="exact"))


def _atlas_exponents(path, options):
    """Atlas exponents at (h, beta1) for the panel momenta (None where the grid lacks the cell, e.g. quick)."""
    with np.load(path) as data:
        h, beta1, ftle = data["h"], data["beta1"], data["ftle"]
        values = []
        for b in options.beta1s:
            rows = np.flatnonzero((h == options.h) & (beta1 == b))
            values.append(float(ftle[rows[0]]) if rows.size == 1 else None)
    return values
