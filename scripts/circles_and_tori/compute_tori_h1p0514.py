"""Shared step: attracting and saddle two-tori at h = 1.0514e-6, recomputed under A_sym.

Paper
-----
main.tex Section 7.2 (label ``sec:c0-secondary-response``) and the captions
of Figures 6 and SM6: section X1 = 0.18905212. The 2026-09-30 text, which
this workflow also checks, gave in Section 6.3 the rotation vectors
Omega/(2 pi) ~ (0.01226026, 0.00502821) (attracting) and
(0.01226366, 0.00507259) (saddle) cycles per P return, and in Section 5.1
"the two-tori shown nearby have defects below 3e-12". Section SM3.6 prints the
leading weighted normal rates -2.288e-6 and +1.178e-6 per P return. The
outputs feed Figure 6, Figure SM6 and Figure SM5.

Owner model decision
--------------------
The legacy figures plotted A_old torus fields (inputs/frozen/tori_h1p0514/
attracting_common.npz, 321x81x6, solved one ulp below H_COMMON, and
saddle_common.npz, 257x65x6) that had only been *checked* under A_sym. Here
both fields are used only as initial guesses. Each is corrected by
Newton-Krylov (``rmsprop_dynamics.tori.correct.correct_torus``) under the A_sym
map at exactly h = H_COMMON = 0x1.1a3ba86837a39p-20, re-solving the rotation
vector Omega. Because the A_old guesses already satisfy the A_sym collocation
equations to about 5e-15, the legacy stopping rule would accept them at
iteration 0 unchanged; the default ``correction.min_steps = 1`` with GMRES
absolute tolerance ``correction.gmres_atol = 0`` forces one genuine A_sym
Newton-Krylov step, whose size is recorded as the distance of the A_sym
torus from the A_old guess.

Computation
-----------
For each torus (G = normalized RMSProp map with A = A_sym, P = G o G):

1. Newton-Krylov correction of  P(K(theta)) = K(theta + Omega)  plus two
   phase-gauge rows, real-FFT block preconditioner (legacy krylov.py +
   fast_krylov.py).
2. Quality (legacy torus.quality): nodal residual, off-grid defects on
   (2n1+1, 2n2+1) and (3n1, 3n2) grids at offsets (0.371, 0.237) and
   (0.1414, 0.618), min tangent singular value, min memory, spectral tails.
   The same diagnostics of the A_old guess under A_sym are recorded.
3. Normal rates (legacy normal.rates, Tables SM4 and SM5): base trial
   n1=2048, n2=256, phase 0, seed 2 (``PAPER_NORMAL_BASE``); finer cross-check
   n1=4096, n2=512, phase (0.73, 1.17), seed 7 (``PAPER_NORMAL_FINE``). Both
   trials discard 100,000 P returns and measure 10^6 and 10^7 returns; the
   cocycle is formed and reduced in chunks of 2^17 returns (``normal_chunk``,
   ``diagnostics.streamed_normal_rates``). The full run checks the tori and
   every weighted and ordinary rate vector bit for bit against round 51
   (``diagnostics.long_window_checks``; lyapunov_uniform_10m_2026-11-24
   phase2.tori() with PULL = 100000).
4. Section X1 = cut, cut = mean X1 of the attracting torus resampled to
   384 x 128 (legacy plot_h10514_torus_pair.py), 257 theta2 values,
   increasing crossings with X2 > -0.5.

Inputs
------
inputs/frozen/model/exact_model.json; inputs/frozen/tori_h1p0514/{attracting,saddle}_common.npz
(A_old initial guesses only).

Outputs
-------
data/attracting_torus.npz, data/saddle_torus.npz  keys K, Omega, h (torus contract)
data/correction.json   Newton-Krylov histories, residuals, distance from the guesses
data/quality.json      quality of the corrected tori and of the A_old guesses under A_sym
data/normal_rates.json base and fine normal-rate trials
data/sections.npz      attracting (257,6), saddle (257,6), phi (257,), X1, h,
                       plus attracting_guess / saddle_guess sections of the A_old guesses

Quick mode
----------
Guesses resampled to 129 x 33, at most 6 Newton iterations, normal rates on
512 x 64 (fine: 1024 x 128) over 16384/32768 returns; relaxed bounds
(Options quick_*), no paper-number checks.

Checks
------
Bounds, tolerances and the rate-sign threshold are Options fields; printed
paper values, expected sign patterns and legacy receipt values are in
reference/printed_values/compute_tori_h1p0514.json (built by maintainers/reference_builders/
build_reference_values_tori.py).

Legacy source
-------------
RMSProp-Dynamics/investigations/torus_downward_2026-09-05/code/{torus.py,
krylov.py, normal.py}, torus_upward_2026-09-05/code/{fast_krylov.py,
common_parameter.py}, symmetric_routes_to_chaos_2026-09-27/code/
{plot_h10514_torus_pair.py, check_h10514_secondary_ns.py}.
"""

import time
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

from rmsprop_dynamics.constants import H_COMMON
from rmsprop_dynamics.diagnostics.long_window_checks import (PAPER_DISCARD_FLOOR, PAPER_MEASURE, check_long_window_arrays,
                                                    check_long_window_values, row_key)
from rmsprop_dynamics.diagnostics.streamed_normal_rates import CHUNK, streamed_torus_normal_rates
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.manifest import sha256_array
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.tori import fourier2
from rmsprop_dynamics.tori.correct import TorusCorrectionOptions, correct_torus
from rmsprop_dynamics.tori.normal import TorusNormalOptions, torus_normal_rates
from rmsprop_dynamics.tori.quality import TorusQualityOptions, torus_quality
from rmsprop_dynamics.tori.section import TorusSectionOptions, torus_section
from rmsprop_dynamics.verification import (check_bitwise, check_bound, check_close, check_equal, check_rounds_to,
                                       check_true, info)
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "compute_tori_h1p0514"
TITLE = "Attracting and saddle two-tori at h = 1.0514e-6 (Newton-Krylov)"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/checksums/array_hashes_nonsurvey.json",
    "inputs/frozen/model/exact_model.json",
    "inputs/frozen/tori_h1p0514/attracting_common.npz",
    "inputs/frozen/tori_h1p0514/saddle_common.npz",
)
OUTPUTS = (
    "outputs/compute_tori_h1p0514/data/attracting_torus.npz",
    "outputs/compute_tori_h1p0514/data/correction.json",
    "outputs/compute_tori_h1p0514/data/normal_rates.json",
    "outputs/compute_tori_h1p0514/data/quality.json",
    "outputs/compute_tori_h1p0514/data/saddle_torus.npz",
    "outputs/compute_tori_h1p0514/data/sections.npz",
)
PAPER_FIGURES = {}
# Manuscript normal-rate protocol (Tables SM4, SM5): 100,000 P returns discarded, 10^6 and 10^7 measured.
PAPER_HORIZONS = (PAPER_MEASURE // 10, PAPER_MEASURE)
PAPER_NORMAL_BASE = TorusNormalOptions(pull=PAPER_DISCARD_FLOOR, horizons=PAPER_HORIZONS)
PAPER_NORMAL_FINE = TorusNormalOptions(n1=4096, n2=512, phase=(0.73, 1.17), seed=7, pull=PAPER_DISCARD_FLOOR,
                                       horizons=PAPER_HORIZONS)

NAMES = ("attracting", "saddle")
GUESS_FILES = MappingProxyType({"attracting": "tori_h1p0514/attracting_common.npz",
                                "saddle": "tori_h1p0514/saddle_common.npz"})


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the shared torus workflow (defaults = the paper's settings: the legacy
    values, with the manuscript's normal-rate trials and normal_chunk = 2^17).

    Fields
    ------
    h                   learning rate of the solve (H_COMMON, exactly 0x1.1a3ba86837a39p-20)
    one_minus_beta      binary64 value of 1 - beta: 'runtime' (1.0 - 0.98, the kernel.cpp /
                        model.py convention of the legacy torus code) or 'literal' (0.02)
    correction          TorusCorrectionOptions: tolerance 1e-12 (legacy common_parameter.py),
                        min_steps 1 and gmres_atol 0.0 (forced A_sym step, see module
                        docstring; the legacy rule is min_steps 0, gmres_atol 1e-13), other
                        GMRES/damping settings legacy
    quality             TorusQualityOptions (legacy grid rules and offsets)
    normal_base         PAPER_NORMAL_BASE (2048 x 256, phase 0, seed 2, pull 100,000, horizons
                        (10^6, 10^7); the legacy trials used pull 8192 and horizons
                        (131072, 262144))
    normal_fine         cross-check PAPER_NORMAL_FINE (4096 x 512, phase (0.73, 1.17), seed 7,
                        same pull and horizons)
    normal_chunk        n > 0: the normal cocycle of each trial is formed and reduced in chunks
                        of n returns (``diagnostics.streamed_normal_rates``; 2^17, the manuscript
                        computation); 0: it is formed at once (``tori.normal.torus_normal_rates``)
    rate_sign_threshold tau of the normal-rate sign counts, passed to both trials (0.0:
                        strict signs, as asserted by legacy check_h10514_secondary_ns.py)
    section             TorusSectionOptions (257 phi, 513 bracket nodes, increasing, X2 > -0.5)
    cut_surface_grid    grid of the attracting-torus surface whose mean X1 is the cut ((384, 128))
    accept_residual     final max-norm Newton residual bound (1e-12)
    accept_offgrid      off-grid defect acceptance bound (1e-10)
    paper_offgrid       bound quoted in the paper ("below 3e-12")
    accept_tangent      min tangent singular value bound (1e-5)
    accept_min_memory   min memory must exceed this (0.0, strict)
    accept_tail         spectral tail bound (1e-10)
    accept_plane_error  max |X1 - cut| of the section points (1e-12)
    fine_rate_rtol      relative agreement of the base and fine leading rates (0.01)
    legacy_offgrid_rtol relative tolerance of the guess off-grid defect vs the legacy receipt (1e-6)
    legacy_nodal_atol   absolute tolerance of the guess nodal residual vs the legacy receipt (1e-14)
    legacy_rate_rtol    relative tolerance of the corrected leading rate vs the legacy A_sym
                        check of the guess (1e-3)
    quick_grid          grid of the resampled guesses in quick mode ((129, 33))
    quick_accept_residual, quick_accept_offgrid, quick_accept_tail, quick_fine_rate_rtol
                        relaxed quick-mode bounds (1e-10, 1e-4, 1e-6, 0.2)

    In quick mode, fields still at their defaults are replaced by QUICK_OVERRIDES.
    """

    h: float = H_COMMON
    one_minus_beta: str = "runtime"
    correction: TorusCorrectionOptions = TorusCorrectionOptions(tolerance=1e-12, min_steps=1, gmres_atol=0.0)
    quality: TorusQualityOptions = TorusQualityOptions()
    normal_base: TorusNormalOptions = PAPER_NORMAL_BASE
    normal_fine: TorusNormalOptions = PAPER_NORMAL_FINE
    normal_chunk: int = CHUNK
    rate_sign_threshold: float = 0.0
    section: TorusSectionOptions = TorusSectionOptions()
    cut_surface_grid: tuple = (384, 128)
    accept_residual: float = 1e-12
    accept_offgrid: float = 1e-10
    paper_offgrid: float = 3e-12
    accept_tangent: float = 1e-5
    accept_min_memory: float = 0.0
    accept_tail: float = 1e-10
    accept_plane_error: float = 1e-12
    fine_rate_rtol: float = 0.01
    legacy_offgrid_rtol: float = 1e-6
    legacy_nodal_atol: float = 1e-14
    legacy_rate_rtol: float = 1e-3
    quick_grid: tuple = (129, 33)
    quick_accept_residual: float = 1e-10
    quick_accept_offgrid: float = 1e-4
    quick_accept_tail: float = 1e-6
    quick_fine_rate_rtol: float = 0.2

    def __post_init__(self):
        super().__post_init__()
        require(self.h > 0, "rmsprop_dynamics:compute_tori_h1p0514:BadH", f"h={self.h}")
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:compute_tori_h1p0514:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(len(self.cut_surface_grid) == 2 and len(self.quick_grid) == 2,
                "rmsprop_dynamics:compute_tori_h1p0514:BadGrid", "grids must be pairs")
        require(self.normal_chunk >= 0, "rmsprop_dynamics:compute_tori_h1p0514:BadChunk", f"normal_chunk={self.normal_chunk}")
        require(self.rate_sign_threshold >= 0, "rmsprop_dynamics:compute_tori_h1p0514:BadThreshold",
                f"rate_sign_threshold={self.rate_sign_threshold}")


QUICK_OVERRIDES = MappingProxyType(dict(
    correction=TorusCorrectionOptions(tolerance=1e-12, min_steps=1, gmres_atol=0.0, max_iterations=6),
    normal_base=TorusNormalOptions(n1=512, n2=64, horizons=(16384, 32768), pull=2048),
    normal_fine=TorusNormalOptions(n1=1024, n2=128, phase=(0.73, 1.17), seed=7, horizons=(16384, 32768),
                                   pull=2048)))


def quick_options(options):
    """Replace the fields still at their defaults by QUICK_OVERRIDES (quick mode).

    Inputs
    ------
    options : Options

    Outputs
    -------
    Options with the quick-mode correction and normal-rate trials.
    """
    defaults = Options.__dataclass_fields__
    return replace(options, **{k: v for k, v in QUICK_OVERRIDES.items()
                               if getattr(options, k) == defaults[k].default})


def run(options=None):
    """Correct both tori under A_sym, measure them, cut them and verify (module docstring)."""
    options = options or Options()
    if options.quick:
        options = quick_options(options)
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, options.one_minus_beta)
    reference = ctx.reference()
    h = options.h
    trials = dict(base=replace(options.normal_base, sign_threshold=options.rate_sign_threshold),
                  fine=replace(options.normal_fine, sign_threshold=options.rate_sign_threshold))

    fields, results, quality, guess_quality, rates, timings, guesses = {}, {}, {}, {}, {}, {}, {}
    for name in NAMES:
        path = ctx.frozen(GUESS_FILES[name], reference["frozen_guess_sha256"][name])
        with np.load(path) as z:
            K0, omega0, stored_h = z["K"].copy(), z["Omega"].copy(), float(z["h"])
        if options.quick:
            K0 = fourier2.resize(K0, *options.quick_grid)
        guesses[name] = dict(K=K0, omega=omega0, stored_h=stored_h)
        started = time.time()
        guess_quality[name] = torus_quality(K0, omega0, h, spec, options.quality)
        result = correct_torus(K0, omega0, h, spec, options.correction)
        timings[f"{name}_guess_quality_and_correction_s"] = round(time.time() - started, 2)
        results[name] = result
        fields[name] = result.k
        started = time.time()
        quality[name] = torus_quality(result.k, result.omega, h, spec, options.quality)
        rates[name] = {label: (streamed_torus_normal_rates(result.k, result.omega, h, spec, trial,
                                                           options.normal_chunk) if options.normal_chunk
                               else torus_normal_rates(result.k, result.omega, h, spec, trial))
                       for label, trial in trials.items()}
        timings[f"{name}_quality_rates_s"] = round(time.time() - started, 2)
        ctx.save_npz(f"{name}_torus.npz", K=np.asarray(result.k), Omega=np.asarray(result.omega),
                     h=np.float64(h))

    surface = fourier2.resize(fields["attracting"], *options.cut_surface_grid)
    cut = float(np.mean(surface[:, :, 0]))
    guess_surface = fourier2.resize(guesses["attracting"]["K"], *options.cut_surface_grid)
    guess_cut = float(np.mean(guess_surface[:, :, 0]))
    started = time.time()
    sections = {name: torus_section(fields[name], cut, options.section) for name in NAMES}
    guess_sections = {name: torus_section(guesses[name]["K"], guess_cut, options.section) for name in NAMES}
    timings["sections_s"] = round(time.time() - started, 2)
    ctx.save_npz("sections.npz", attracting=np.asarray(sections["attracting"].points),
                 saddle=np.asarray(sections["saddle"].points), phi=np.asarray(sections["attracting"].phi),
                 X1=np.float64(cut), h=np.float64(h),
                 attracting_guess=np.asarray(guess_sections["attracting"].points),
                 saddle_guess=np.asarray(guess_sections["saddle"].points), X1_guess=np.float64(guess_cut))

    ctx.save_json("correction.json", {name: _correction_record(results[name], guesses[name], h) for name in NAMES})
    ctx.save_json("quality.json", {name: dict(newton_tolerance=options.correction.tolerance,
                                              corrected=quality[name].as_dict(),
                                              A_old_guess_under_A_sym=guess_quality[name].as_dict())
                                   for name in NAMES})
    ctx.save_json("normal_rates.json", {name: {k: v.as_dict() for k, v in rates[name].items()} for name in NAMES})
    check_long_window_arrays(ctx, *(f"{name}_torus.npz" for name in NAMES))
    check_long_window_values(ctx, "normal rates", {row_key(name, label, row["horizon"], field): row[field]
                                               for name in NAMES for label, trial in rates[name].items()
                                               for row in trial.rows for field in ("weighted", "ordinary")})

    _checks(ctx, options, trials, reference, results, quality, guess_quality, rates, sections, guess_sections, cut,
            guess_cut)
    ctx.note(h_hex=float(h).hex(), timings=timings, section_cut_X1=cut, section_cut_X1_hex=cut.hex(),
             **{f"{name}_Omega": results[name].omega.tolist() for name in NAMES},
             **{f"{name}_Omega_over_2pi": (results[name].omega / (2 * np.pi)).tolist() for name in NAMES},
             **{f"{name}_rates_base": rates[name]["base"].rates.tolist() for name in NAMES},
             **{f"{name}_rates_fine": rates[name]["fine"].rates.tolist() for name in NAMES},
             **{f"{name}_max_change_from_A_old_guess": results[name].max_change_k for name in NAMES},
             **{f"{name}_section_max_change_from_A_old_guess":
                float(np.max(np.abs(sections[name].points - guess_sections[name].points))) for name in NAMES})
    return ctx.finish(model_binding(spec, model))


def _correction_record(result, guess, h):
    return dict(h_hex=float(h).hex(), guess_stored_h_hex=float(guess["stored_h"]).hex(),
                guess_shape=list(np.shape(guess["K"])), converged=bool(result.converged),
                failure=result.failure, initial_residual=result.initial_residual, final_residual=result.residual,
                iterations=list(result.iterations), max_change_K_from_A_old_guess=result.max_change_k,
                change_Omega=result.change_omega.tolist(), Omega=result.omega.tolist(),
                Omega_over_2pi=(result.omega / (2 * np.pi)).tolist(),
                corrected_K_content_sha256=sha256_array(np.asarray(result.k)))


def _trial(normal_options):
    return [normal_options.n1, normal_options.n2, *normal_options.phase, normal_options.seed]


def _checks(ctx, options, trials, reference, results, quality, guess_quality, rates, sections, guess_sections, cut,
            guess_cut):
    quick = options.quick
    paper = reference["paper"]
    legacy = reference["legacy_A_sym_checks_of_A_old_fields"]
    ctx.check(check_equal("h (hex)", float(options.h).hex(), reference["h_hex"], paper["h_source"]),
              info("rate sign threshold tau (per P return)", options.rate_sign_threshold))
    if quick:
        ctx.check(info("normal fine trial (n1, n2, phase, seed) [quick override]", _trial(trials["fine"])))
    else:
        ctx.check(check_equal("normal fine trial (n1, n2, phase, seed)", _trial(trials["fine"]),
                              reference["fine_trial"]["values"], reference["fine_trial"]["source"]))
    residual_bound = options.quick_accept_residual if quick else options.accept_residual
    offgrid_bound = options.quick_accept_offgrid if quick else options.accept_offgrid
    tail_bound = options.quick_accept_tail if quick else options.accept_tail
    rate_rtol = options.quick_fine_rate_rtol if quick else options.fine_rate_rtol
    for name in NAMES:
        result, q = results[name], quality[name]
        ctx.check(
            check_true(f"{name}: Newton-Krylov converged", result.converged, "acceptance gate", note=result.failure),
            check_bound(f"{name}: final residual", result.residual, "acceptance gate", upper=residual_bound),
            check_bound(f"{name}: off-grid defect", q.offgrid, "acceptance gate", upper=offgrid_bound),
            check_bound(f"{name}: min tangent singular value", q.min_tangent_singular, "acceptance gate",
                        lower=options.accept_tangent),
            check_bound(f"{name}: min memory (strictly above accept_min_memory)", q.min_memory, "acceptance gate",
                        lower=float(np.nextafter(options.accept_min_memory, np.inf))),
            check_bound(f"{name}: spectral tail theta1", q.tail1, "acceptance gate", upper=tail_bound),
            check_bound(f"{name}: spectral tail theta2", q.tail2, "acceptance gate", upper=tail_bound),
            info(f"{name}: A_sym residual of the A_old guess", result.initial_residual),
            info(f"{name}: max |K - K_guess|", result.max_change_k),
            info(f"{name}: Omega - Omega_guess", result.change_omega.tolist()),
            info(f"{name}: Newton iterations", len(result.iterations) - 1),
        )
        expected = reference["sign_pattern"][name]
        for label, trial in rates[name].items():
            ctx.check(check_equal(f"{name}: normal-rate sign counts ({label}; +, - beyond tau)",
                                  [trial.count_positive, trial.count_negative], expected,
                                  reference["sign_pattern"]["source"], mode="exact",
                                  note=f"tau={trial.sign_threshold}; rates={trial.rates.tolist()}"))
        base, fine = rates[name]["base"], rates[name]["fine"]
        ctx.check(check_close(f"{name}: leading rate fine vs base", float(fine.rates[0]), float(base.rates[0]),
                              "cross-check stability", rtol=rate_rtol))
        if not quick:
            printed = paper["omega_over_2pi"][name]
            omega = results[name].omega / (2 * np.pi)
            rate_reference = reference["paper_rates"]
            ctx.check(check_rounds_to(f"{name}: Omega_1/(2 pi)", omega[0], printed[0], paper["omega_source"]),
                      check_rounds_to(f"{name}: Omega_2/(2 pi)", omega[1], printed[1], paper["omega_source"]),
                      check_rounds_to(f"{name}: leading normal rate per P", base.rates[0],
                                      rate_reference["leading_rate"][name], rate_reference["rates_source"]),
                      check_bound(f"{name}: off-grid defect below paper bound", q.offgrid, paper["offgrid_source"],
                                  upper=options.paper_offgrid),
                      check_close(f"{name}: guess quality reproduces legacy A_sym check (offgrid)",
                                  guess_quality[name].offgrid, legacy[name]["offgrid"], legacy["source"],
                                  rtol=options.legacy_offgrid_rtol),
                      check_close(f"{name}: guess nodal residual reproduces legacy", guess_quality[name].nodal_residual,
                                  legacy[name]["nodal_residual"], legacy["source"], atol=options.legacy_nodal_atol),
                      check_close(f"{name}: leading rate vs legacy A_sym check of the guess", float(base.rates[0]),
                                  legacy[name]["leading_rate_262144"], legacy["rates_source"],
                                  rtol=options.legacy_rate_rtol),
                      check_bitwise(f"{name}: guess section (content sha256)",
                                    sha256_array(np.asarray(guess_sections[name].points)),
                                    legacy["sections_content_sha256"][name], legacy["sections_source"],
                                    decisive=False,
                                    note="A_old guess sections vs the legacy section file; decided by the "
                                         "section-cut and quality checks of this receipt"))
    ctx.check(info("section roots per phi (torus_section raises unless exactly one)",
                   sorted({c for s in sections.values() for c in s.roots_found})),
              check_bound("sections: max plane error", max(s.max_plane_error for s in sections.values()),
                          "brentq xtol", upper=options.accept_plane_error))
    if not quick:
        ctx.check(check_rounds_to("section cut X1", cut, paper["section_cut"], paper["section_source"]),
                  check_equal("guess section cut (hex) reproduces legacy", guess_cut.hex(), legacy["section_cut_hex"],
                              legacy["source"], mode="exact"),
                  info("section cut change from the A_old guess", cut - guess_cut))
