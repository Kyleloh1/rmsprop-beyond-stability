"""Figure 3: sequential bifurcation diagram and full-state FTLE strip for A_sym (Section 7).

Paper
-----
main.tex, label ``fig:rmsprop-master-bifurcation-diagram``, asset
``Bif-Analysis-Images/rmsprop_bifurcation_ftle.pdf``. Section SM3.4 gives
the settings of the current figure (see "Manuscript version" below). The
2026-09-30 caption, which the default options follow: the upper
cloud carries a single state through 9,000 increasing learning rates, each
with 50,000 discarded G steps and 150 plotted X_1 values; the middle panel is
the leading full-state exponent per G step from independent starts with
50,000 discarded and 20,000 measured steps; the bottom panels enlarge
h in [0.9, 1.4]e-6 and [1.8, 2.0]e-6; the dashed line marks h_*.

Computation
-----------
(a, c, d) ``kernels.sweeps.master_sweep`` over the frozen 9,000-point grid
(inputs/frozen/master_sweep/master_sweep_h.npy) with jitter
1e-8 (U - 0.5), U = default_rng(20260928).random((9000, 3)); per row
X += jitter, W = fmax(W, 1e-8), then 50,150 steps of

    g = A X,  W = sqrt(0.98 W*W + 0.02 g*g),  X = X - g/(W + 1e-7/h)

(1-beta = the literal 0.02 of the C++ source, ``sweep.one_minus_beta``),
recording X_1 for the last 150 steps. A non-finite state raises
rmsprop_dynamics:sweeps:NonFiniteSweep (the C++ program exits with status 6).
(b) ``ensemble.batch_ftle`` on h = unique(linspace(0.1e-6, 3e-6, 320) U 16
event values) from the canonical start (1-beta = 1.0-0.98 at run time, as
run_comparison.py, ``ftle.one_minus_beta``), 50,000 + 20,000 steps, 4 blocks;
red markers where the exponent exceeds 1e-3 and every block is positive.

Manuscript version (``paper``)
------------------------------
Panel (a) carries the zero-memory state (W_0 = 0, no memory floor in the first
run) through the 9,000 rates; panel (b) draws the long-protocol curve of the
upstream ``lyapunov_protocols`` (1.6e7 P discarded, 10^4 P warm-up, 10^7 P
measured in ten blocks, per G step; SIADS revision of 2026-11-23) without
class markers. The full manuscript run checks the carried sweep against the
zero-memory manuscript run and the plotted rates bit for bit against the saved 10^7-iteration runs
(``diagnostics.long_window_checks``; lyapunov_10m_2026-11-23 draw_master()).

Verification tiers
------------------
Sweep: the reconstructed input table must equal the legacy input file
(decisive, bitwise); the output bytes vs the legacy x1 file (bitwise,
non-decisive: legacy build flags unknown); per-h-bin quantile envelope
(decisive, statistical; every populated legacy bin must be compared).
FTLE strip: this port sums A X left to right (the FMA-free reference
arithmetic) and is compared statistically with the legacy strip (decisive).
The opt-in legacy-arithmetic tier (``legacy_blas_check``) repeats the strip
with the legacy Accelerate rounding of x @ A.T ('blas_fma_chain') and
compares it bitwise with the legacy strip (decisive).

Inputs
------
inputs/frozen/model/exact_model.json (A_sym);
inputs/frozen/master_sweep/master_sweep_h.npy (the 9,000 learning rates).

Outputs
-------
data/A_sym_master_sweep_input.bin  reconstructed input table (legacy layout)
data/master_sweep.npz              h, x1 (9000,150), final_state
data/A_sym_master_sweep_x1.bin     x1 in the legacy layout
data/master_ftle.npz               h, largest_ftle_per_G, block_min_per_G, block_le, classification
data/master_ftle_legacy_blas.npz   the same with the legacy BLAS rounding (legacy-arithmetic tier)
data/master_summary.json
figures/rmsprop_bifurcation_ftle.pdf

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/
asym_master_sweep.cpp, asym_master_ftle.py (run_batch of
comparison-experiments/run_comparison.py with A = A_sym), plot_asym_master.py.
"""

import hashlib
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np

from rmsprop_dynamics.constants import PAPER_START_Z0
from rmsprop_dynamics.diagnostics.long_window_checks import check_long_window_values
from rmsprop_dynamics.diagnostics.zero_memory_checks import check_paper_arrays
from rmsprop_dynamics.constants import H_STAR_OUTSIDE, START_Z0
from rmsprop_dynamics.ensemble.batch_ftle import BatchFTLEOptions, batch_ftle
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.manifest import sha256_array
from rmsprop_dynamics.kernels.sweeps import (MasterSweepOptions, binned_quantiles, compare_envelopes, master_sweep,
                                         master_sweep_input_table)
from rmsprop_dynamics.model.spec import RMSPropMapSpec, load_exact_model
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_bitwise, check_bound, check_equal, check_true, info
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "master_bifurcation"
TITLE = "Figure 3: sequential bifurcation diagram and FTLE strip"
REQUIRES = ("lyapunov_protocols",)
PAPER_FIGURES = {"rmsprop_bifurcation_ftle.pdf": "Bif-Analysis-Images/rmsprop_bifurcation_ftle.pdf"}
# Options of the submitted manuscript's version (``reproduce.py run``).
# design_width_pt is the printed width the figure was laid out for; see plotting.paper.
PAPER_OPTIONS = dict(style="paper", design_width_pt=468.0)

FTLE_EVENTS = (2e-7 / 1.18, 5.5222245969e-7, 9.57756775e-7, 9.9246010318e-7, 1.0464e-6, 1.0491e-6, 1.05147235e-6,
               1.05169625e-6, 1.05287827e-6, 1.05356624e-6, 1.13502593e-6, 1.8169423874228e-6,
               1.8856622670608117e-6, 1.90161330e-6, 1.93e-6, 2.81624e-6)


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure 3 workflow (defaults = the legacy programs).

    Fields
    ------
    sweep               MasterSweepOptions (50,000 + 150 steps, start 1e-8, W floor 1e-8;
                        1-beta = sweep.one_minus_beta, the literal 0.02 of asym_master_sweep.cpp)
    jitter_seed         PCG64 seed of the per-row jitter (20260928)
    jitter_amplitude    jitter = amplitude (U - 0.5) (1e-8)
    ftle_linspace       (start, stop, count) of the uniform FTLE grid (0.1e-6, 3e-6, 320)
    ftle_events         learning rates added to the FTLE grid (16 legacy event values, FTLE_EVENTS)
    ftle_start          initial state of every FTLE lane (canonical start)
    ftle                BatchFTLEOptions (50,000 + 20,000 steps, tail 256, 4 blocks, 'left_to_right';
                        1-beta = ftle.one_minus_beta, 1.0-0.98 at run time as run_comparison.py)
    legacy_blas_check   opt-in legacy-arithmetic tier: repeat the strip with the legacy
                        Accelerate rounding and check it bitwise, decisively (True)
    ftle_plot_rounding  strip drawn in panel (b): 'left_to_right' (default, reference arithmetic)
                        or 'blas_fma_chain' (the legacy-rounding run; regenerates the published
                        panel exactly; requires legacy_blas_check)
    quick_rows          sweep rows (a prefix of the full sweep) in quick mode (400)
    quick_ftle_stride   quick mode keeps every n-th FTLE lane (16)
    quick_ftle_burn, quick_ftle_measure, quick_ftle_tail
                        FTLE steps and tail length in quick mode (5,000, 2,000, 128)
    positive_threshold  red markers where largest > threshold and block_min > 0 (1e-3)
    envelope_edges      (start, stop, count) of h bin edges for the sweep envelope (0.15e-6, 3e-6, 58)
    envelope_quantiles  (0.01, 0.5, 0.99)
    envelope_tolerance, envelope_max, envelope_fraction   decisive sweep bands (0.05, 0.15, 0.85)
    contracting_level   lanes whose legacy exponent is below this are contracting (-1e-4)
    contracting_tolerance  accepted |difference| on contracting lanes (1e-9)
    positive_count_band accepted |difference| in the number of red-marker lanes (12)
    ftle_windows        (lower, upper, band) in units of 1e-6: mean exponent over the window
                        must agree with the legacy strip within band
                        ((1.0, 1.4, 5e-4), (1.8, 2.0, 1e-3), (2.4, 2.9, 5e-4))
    agreement_fraction  smallest accepted fraction of lanes with the legacy label (0.8)
    figsize             (6.75, 5.0)
    rc_overrides        rcParams added to the 'serif_dejavu_8' preset (label and title size 8,
                        tick labels 7.5)
    height_ratios       (2.25, 0.9, 1.55); grid_spacing (hspace, wspace) = (0.34, 0.17)
    cloud_style         (colour, size, alpha) of the top cloud ('#145a87', 0.08, 0.27)
    zoom_style          (size, alpha) of the zoom clouds (0.1, 0.30)
    ftle_line           (colour, width) ('#155e9a', 0.9)
    marker_style        (colour, size) of the red markers ('#c95a36', 4)
    guide_colour        colour of the h_* and zero lines ('#777777')
    guide_widths        (h_* line width, zero line width) = (0.7, 0.6)
    xlim                (0, 3) in units of 1e-6
    zooms               ((0.9, 1.4, '(c) ...'), (1.8, 2.0, '(d) ...'))
    h_star              h_* = 2e-7/1.18 (constants.H_STAR_OUTSIDE, the legacy HSTAR)
    subplots_adjust     (left, right, top, bottom) = (.085, .985, .96, .09)
    dpi                 350
    """

    sweep: MasterSweepOptions = MasterSweepOptions()
    jitter_seed: int = 20260928
    jitter_amplitude: float = 1e-8
    ftle_linspace: tuple = (0.10e-6, 3e-6, 320)
    ftle_events: tuple = FTLE_EVENTS
    ftle_start: tuple = START_Z0
    ftle: BatchFTLEOptions = BatchFTLEOptions()
    legacy_blas_check: bool = True
    ftle_plot_rounding: str = "left_to_right"
    quick_rows: int = 400
    quick_ftle_stride: int = 16
    quick_ftle_burn: int = 5000
    quick_ftle_measure: int = 2000
    quick_ftle_tail: int = 128
    positive_threshold: float = 1e-3
    envelope_edges: tuple = (0.15e-6, 3e-6, 58)
    envelope_quantiles: tuple = (0.01, 0.5, 0.99)
    envelope_tolerance: float = 0.05
    envelope_max: float = 0.15
    envelope_fraction: float = 0.85
    contracting_level: float = -1e-4
    contracting_tolerance: float = 1e-9
    positive_count_band: int = 12
    ftle_windows: tuple = ((1.0, 1.4, 5e-4), (1.8, 2.0, 1e-3), (2.4, 2.9, 5e-4))
    agreement_fraction: float = 0.8
    figsize: tuple = (6.75, 5.0)
    rc_overrides: tuple = (("axes.labelsize", 8), ("axes.titlesize", 8), ("xtick.labelsize", 7.5),
                           ("ytick.labelsize", 7.5))
    height_ratios: tuple = (2.25, 0.9, 1.55)
    grid_spacing: tuple = (0.34, 0.17)
    cloud_style: tuple = ("#145a87", 0.08, 0.27)
    zoom_style: tuple = (0.1, 0.30)
    ftle_line: tuple = ("#155e9a", 0.9)
    marker_style: tuple = ("#c95a36", 4.0)
    guide_colour: str = "#777777"
    guide_widths: tuple = (0.7, 0.6)
    xlim: tuple = (0.0, 3.0)
    zooms: tuple = ((0.9, 1.4, r"(c) $h\in[0.9,1.4]$"), (1.8, 2.0, r"(d) $h\in[1.8,2.0]$"))
    h_star: float = H_STAR_OUTSIDE
    subplots_adjust: tuple = (0.085, 0.985, 0.96, 0.09)
    dpi: int = 350

    def __post_init__(self):
        super().__post_init__()
        require(self.quick_rows >= 1 and self.quick_ftle_stride >= 1 and len(self.zooms) == 2,
                "rmsprop_dynamics:fig03:BadOptions", "quick_rows >= 1, quick_ftle_stride >= 1 and two zoom panels")
        require(self.ftle_plot_rounding == "left_to_right" or
                (self.ftle_plot_rounding == "blas_fma_chain" and self.legacy_blas_check),
                "rmsprop_dynamics:fig03:BadPlotRounding",
                "ftle_plot_rounding must be 'left_to_right', or 'blas_fma_chain' with legacy_blas_check")

    def ftle_grid(self):
        """The legacy FTLE grid.

        Inputs
        ------
        None (uses ftle_linspace and ftle_events).

        Outputs
        -------
        (n,) float64 np.unique(np.r_[np.linspace(*ftle_linspace), ftle_events]).
        """
        start, stop, count = self.ftle_linspace
        return np.unique(np.r_[np.linspace(start, stop, int(count)), np.asarray(self.ftle_events, dtype=float)])


def run(options=None):
    """Run the sweep and the FTLE strip, draw Figure 3 and verify them (see module docstring)."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options)
    model = load_exact_model(ctx.exact_model_path())
    spec_sweep = RMSPropMapSpec(a=model.a, beta=options.sweep.beta, one_minus_beta=options.sweep.one_minus_beta,
                                epsilon=options.sweep.epsilon, label="A_sym (master sweep)")
    spec_ftle = RMSPropMapSpec(a=model.a, beta=options.ftle.beta, one_minus_beta=options.ftle.one_minus_beta,
                               epsilon=options.ftle.epsilon, label="A_sym (FTLE strip)")
    ref = ctx.reference()

    # --- (a, c, d) sequential sweep ------------------------------------
    h_path = ctx.frozen("master_sweep/master_sweep_h.npy", ref["frozen_h_grid_sha256"]["sha256"])
    h_grid = np.load(h_path)
    table = master_sweep_input_table(h_grid, options.jitter_seed, options.jitter_amplitude)
    table_bytes = np.ascontiguousarray(table, dtype="<f8").tobytes()
    ctx.save_bytes("A_sym_master_sweep_input.bin", table_bytes)
    rows = min(options.quick_rows, len(table)) if options.quick else len(table)
    if options.version == "paper":
        first = master_sweep(table[:1], model.a, replace(options.sweep, start_w=PAPER_START_Z0[3:], w_floor=0.))
        if rows > 1:
            rest = master_sweep(table[1:rows], model.a,
                                replace(options.sweep, start_x=tuple(first.final_state[:3]),
                                        start_w=tuple(first.final_state[3:])))
            sweep = replace(rest, h=np.r_[first.h, rest.h], x1=np.vstack((first.x1, rest.x1)))
        else:
            sweep = first
        ctx.save_npz("master_sweep.npz", h=sweep.h, x1=sweep.x1, final_state=sweep.final_state)
        with np.load(ctx.upstream("lyapunov_protocols") / "data/protocols.npz") as protocols:
            plot_h = protocols["h"]
            plot_rates = SimpleNamespace(largest_le=protocols["long"], block_min_le=protocols["block_min"])
        ctx.check(check_true("Figure 3(b) protocol grid", np.array_equal(plot_h, options.ftle_grid()),
                             "Figure 3 and Figure SM1"),
                  check_equal("Carried-sweep shape", list(sweep.x1.shape), [rows, 150], "Figure 3"))
        check_paper_arrays(ctx, "master_sweep.npz")
        check_long_window_values(ctx, "Figure 3(b) plotted rates", dict(h=plot_h, long=plot_rates.largest_le,
                                                                     block_min=plot_rates.block_min_le))
        _plot(ctx, options, sweep, plot_h, plot_rates)
        ctx.note(sweep_rows=rows, first_memory=list(PAPER_START_Z0[3:]))
        return ctx.finish(model_binding([spec_sweep, spec_ftle], model))
    sweep = master_sweep(table[:rows], model.a, options.sweep)
    sweep_bytes = sweep.legacy_bytes()
    ctx.save_npz("master_sweep.npz", h=sweep.h, x1=sweep.x1, final_state=sweep.final_state)
    ctx.save_bytes("A_sym_master_sweep_x1.bin", sweep_bytes)

    # --- (b) FTLE strip -------------------------------------------------
    ftle_h = options.ftle_grid()
    ftle_options = options.ftle
    if options.quick:
        ftle_h = ftle_h[::options.quick_ftle_stride]
        ftle_options = replace(ftle_options, burn=options.quick_ftle_burn, measure=options.quick_ftle_measure,
                               tail_length=options.quick_ftle_tail)
    starts = np.tile(np.array(options.ftle_start), (ftle_h.size, 1))
    lanes_inside = np.zeros(ftle_h.size, bool)
    ftle = batch_ftle(ftle_h, lanes_inside, starts, model.a, ftle_options)
    ctx.save_npz("master_ftle.npz", h=ftle_h, largest_ftle_per_G=ftle.largest_le, block_min_per_G=ftle.block_min_le,
                 block_le=ftle.block_le, classification=ftle.classification)
    blas = None
    if options.legacy_blas_check:
        blas = batch_ftle(ftle_h, lanes_inside, starts, model.a, replace(ftle_options, matvec_order="blas_fma_chain"))
        ctx.save_npz("master_ftle_legacy_blas.npz", h=ftle_h, largest_ftle_per_G=blas.largest_le,
                     block_min_per_G=blas.block_min_le, block_le=blas.block_le, classification=blas.classification)
    plot_h = ftle_h
    plot_rates = blas if options.ftle_plot_rounding == "blas_fma_chain" else ftle
    _plot(ctx, options, sweep, plot_h, plot_rates)

    # --- checks -----------------------------------------------------------
    cap, receipt, script = ref["caption"], ref["legacy_receipt"], ref["legacy_script"]
    ctx.check(check_equal("sweep: discarded G steps per h", options.sweep.burn, cap["burn_G"], cap["source"]),
              check_equal("sweep: plotted X_1 values per h", options.sweep.record, cap["record_G"], cap["source"]),
              check_equal("sweep: 1-beta = legacy literal", options.sweep.one_minus_beta,
                          script["sweep_one_minus_beta"], script["sweep_source"]),
              check_equal("FTLE: 1-beta = legacy run-time value", options.ftle.one_minus_beta,
                          script["ftle_one_minus_beta"], script["ftle_source"]),
              check_equal("zoom windows (1e-6)", [list(z[:2]) for z in options.zooms], cap["zoom_windows_1e-6"],
                          cap["source"]),
              check_equal("dashed line h_* = legacy HSTAR", options.h_star, script["h_star"], script["plot_source"]),
              check_bitwise("sweep input table (sha256 of the legacy layout)",
                            hashlib.sha256(table_bytes).hexdigest(), ref["legacy_input_table_sha256"]["sha256"],
                            ref["legacy_input_table_sha256"]["source"],
                            note="decisive: h grid + reconstructed jitter reproduce the legacy input file"))
    if options.quick:
        prefix = ref["legacy_x1_prefix"]
        if rows == prefix["rows"]:
            ctx.check(check_bitwise("sweep prefix vs legacy x1 (sha256)", hashlib.sha256(sweep_bytes).hexdigest(),
                                    prefix["sha256"], prefix["source"], decisive=False,
                                    note="non-decisive: legacy build flags unknown"))
    else:
        ctx.check(
            check_equal("sweep: number of learning rates", rows, cap["h_count"], cap["source"]),
            check_equal("FTLE: discarded G steps", ftle_options.burn, cap["ftle_burn_G"], cap["source"]),
            check_equal("FTLE: measured G steps", ftle_options.measure, cap["ftle_measure_G"], cap["source"]),
            check_equal("FTLE: number of lanes", int(ftle_h.size), receipt["ftle_h_count"], receipt["source"]),
            check_bitwise("FTLE h grid (content sha256)", sha256_array(ftle_h), ref["legacy_ftle"]["h_sha256"],
                          ref["legacy_ftle"]["source"]),
            check_bitwise("sweep x1 vs legacy file (sha256)", hashlib.sha256(sweep_bytes).hexdigest(),
                          ref["legacy_x1_sha256"]["sha256"], ref["legacy_x1_sha256"]["source"], decisive=False,
                          note="non-decisive (legacy build flags unknown); the envelope checks decide"))
        ctx.check(*_envelope_checks(options, ref, sweep))
        ctx.check(*_ftle_checks(options, ref, ftle_h, ftle, blas))
    positive = (ftle.largest_le > options.positive_threshold) & (ftle.block_min_le > 0)
    ctx.save_json("master_summary.json", dict(
        sweep_rows=int(rows), sweep_final_state=sweep.final_state.tolist(), ftle_lanes=int(ftle_h.size),
        ftle_positive_marker_lanes=int(positive.sum()),
        ftle_class_counts={label: int(np.sum(ftle.classification == label)) for label in set(ftle.classification)},
        time_unit="exponents per G step"))
    ctx.note(sweep_rows=int(rows), ftle_positive_marker_lanes=int(positive.sum()))
    return ctx.finish(model_binding([spec_sweep, spec_ftle], model))


def _envelope_checks(options, ref, sweep):
    legacy_env = ref["legacy_envelope"]
    edges = np.linspace(*options.envelope_edges[:2], int(options.envelope_edges[2]))
    require(np.array_equal(np.array(legacy_env["edges"]), edges) and
            list(legacy_env["quantiles"]) == list(options.envelope_quantiles),
            "rmsprop_dynamics:fig03:EnvelopeMismatch", "envelope definition differs from the stored reference")
    envelope = binned_quantiles(sweep.h, sweep.x1, edges, options.envelope_quantiles)
    summary = compare_envelopes(envelope, np.array(legacy_env["values"], dtype=float), options.envelope_tolerance)
    return (check_true("sweep envelope: every populated legacy bin compared, none one-sided", summary["complete"],
                       legacy_env["source"],
                       note=f"{summary['compared_bins']} of {summary['reference_bins']} bins compared"),
            check_bound("sweep envelope: largest quantile difference vs legacy", summary["max_abs"],
                        legacy_env["source"], upper=options.envelope_max, mode="statistical",
                        note="decisive tier (bins of 0.05e-6; 1%, 50%, 99% quantiles)"),
            check_bound(f"sweep envelope: fraction of bins within {options.envelope_tolerance}",
                        summary["fraction_within"], legacy_env["source"], lower=options.envelope_fraction,
                        mode="statistical", note="decisive tier"))


def _ftle_checks(options, ref, ftle_h, ftle, blas):
    legacy = ref["legacy_ftle"]
    source = legacy["source"]
    legacy_largest = np.array(legacy["largest_ftle_per_G"])
    legacy_min = np.array(legacy["block_min_per_G"])
    legacy_labels = np.array(legacy["classification"])
    checks = []
    if blas is not None:
        checks += [
            check_bitwise("FTLE (legacy BLAS rounding): largest (content sha256)", sha256_array(blas.largest_le),
                          legacy["largest_sha256"], source,
                          note="opt-in legacy-arithmetic tier (decisive): Accelerate x @ A.T rounding"),
            check_bitwise("FTLE (legacy BLAS rounding): block minimum (content sha256)",
                          sha256_array(blas.block_min_le), legacy["block_min_sha256"], source,
                          note="opt-in legacy-arithmetic tier (decisive)"),
            check_true("FTLE (legacy BLAS rounding): classification identical",
                       list(blas.classification) == list(legacy_labels), source, mode="bitwise",
                       note="opt-in legacy-arithmetic tier (decisive)")]
    difference = np.abs(ftle.largest_le - legacy_largest)
    contracting = legacy_largest < options.contracting_level
    positive_new = (ftle.largest_le > options.positive_threshold) & (ftle.block_min_le > 0)
    positive_old = (legacy_largest > options.positive_threshold) & (legacy_min > 0)
    agreement = float(np.mean(ftle.classification == legacy_labels))
    checks += [
        check_true("FTLE: contracting legacy lanes present", bool(contracting.any()), source,
                   note=f"{int(contracting.sum())} lanes with legacy exponent < {options.contracting_level}"),
        check_bound("FTLE: max |difference| on contracting lanes",
                    float(difference[contracting].max()) if contracting.any() else float("nan"), source,
                    upper=options.contracting_tolerance, mode="statistical"),
        check_bound("FTLE: red-marker lane count difference", abs(int(positive_new.sum()) - int(positive_old.sum())),
                    source, upper=options.positive_count_band, mode="statistical",
                    note=f"new {int(positive_new.sum())}, legacy {int(positive_old.sum())}"),
        check_bound("FTLE: fraction of lanes with the legacy label", agreement, source,
                    lower=options.agreement_fraction, mode="statistical"),
        info("FTLE: max |difference| over all lanes", float(difference.max()))]
    h_micro = ftle_h * 1e6
    for lower, upper, band in options.ftle_windows:
        window = (h_micro >= lower) & (h_micro <= upper)
        new = float(ftle.largest_le[window].mean()) if window.any() else float("nan")
        old = float(legacy_largest[window].mean()) if window.any() else float("nan")
        checks.append(check_bound(f"FTLE: mean exponent on h in [{lower}, {upper}]e-6, |new - legacy|",
                                  abs(new - old), source, upper=band, mode="statistical",
                                  note=f"{int(window.sum())} lanes; new {new:.6g}, legacy {old:.6g} per G"))
    return tuple(checks)


def _plot(ctx, options, sweep, ftle_h, ftle):
    import matplotlib.pyplot as plt
    apply_style("serif_dejavu_8", options.style, **dict(options.rc_overrides))
    hp = np.repeat(sweep.h * 1e6, sweep.x1.shape[1])
    x = sweep.x1.ravel()
    fig = plt.figure(figsize=options.figsize, facecolor="white")
    grid = fig.add_gridspec(3, 2, height_ratios=list(options.height_ratios), hspace=options.grid_spacing[0],
                            wspace=options.grid_spacing[1])
    ax = fig.add_subplot(grid[0, :])
    le = fig.add_subplot(grid[1, :], sharex=ax)
    a = fig.add_subplot(grid[2, 0])
    b = fig.add_subplot(grid[2, 1], sharey=a)
    colour, size, alpha = options.cloud_style
    guide_width, zero_width = options.guide_widths
    ax.scatter(hp, x, s=size, c=colour, alpha=alpha, lw=0, rasterized=True)
    ax.set(xlim=options.xlim, ylabel=r"$X_1$")
    heading = "(a) Bifurcation diagram" if options.version == "paper" else "(a) Sequential orbit cloud"
    ax.set_title(heading, loc="left")
    ax.axvline(options.h_star * 1e6, color=options.guide_colour, lw=guide_width, ls="--")
    ax.tick_params(labelbottom=False)
    hh = ftle_h * 1e6
    largest, block_min = ftle.largest_le, ftle.block_min_le
    line_colour, line_width = options.ftle_line
    le.plot(hh, largest, color=line_colour, lw=line_width)
    if options.version != "paper":
        mask = (largest > options.positive_threshold) & (block_min > 0)
        marker_colour, marker_size = options.marker_style
        le.scatter(hh[mask], largest[mask], s=marker_size, color=marker_colour, rasterized=True, zorder=3)
    le.axhline(0, color=options.guide_colour, lw=zero_width)
    le.axvline(options.h_star * 1e6, color=options.guide_colour, lw=guide_width, ls="--")
    le.set(xlim=options.xlim, ylabel=r"FTLE per $G$")
    le.set_title("(b) Leading full-state exponent", loc="left")
    zoom_size, zoom_alpha = options.zoom_style
    for panel, (lo, hi, label) in zip((a, b), options.zooms):
        sel = (hp >= lo) & (hp <= hi)
        panel.scatter(hp[sel], x[sel], s=zoom_size, c=colour, alpha=zoom_alpha, lw=0, rasterized=True)
        panel.set_xlim(lo, hi)
        panel.set_xlabel(r"$h\;(10^{-6})$")
        panel.set_title(label, loc="left")
    a.set_ylabel(r"$X_1$")
    b.tick_params(labelleft=False)
    left, right, top, bottom = options.subplots_adjust
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
    ctx.save_figure(fig, "rmsprop_bifurcation_ftle.pdf", dpi=options.dpi)
