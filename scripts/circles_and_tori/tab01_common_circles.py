"""Table 1: return rotations and leading normal rates of the four circles at h = 1.0514e-6.

For C_NS, C0, C1, C2 the table gives rho_P = omega/pi (8 decimals) and the leading normal rate per P = G^2
return (4 significant digits, explicit sign): the first weighted rate of the compute_circles_h1p0514 trial
that discards 100,000 P returns and measures 10^7 from phase 0. That trial is set only by the upstream
options table_horizon and table_phase; this script checks it against the printed trial. Writes the table
as CSV and LaTeX.
"""

import json
from dataclasses import dataclass
from types import MappingProxyType

from rmsprop_dynamics.constants import H_COMMON
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.checkpoints import load_circle_pair
from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.verification import check_equal, check_rounds_to, check_true, info
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "tab01_common_circles"
TITLE = "Table 1: rho_P and leading normal rates of C_NS, C0, C1, C2 at h = 1.0514e-6"
INPUTS = (
    "inputs/saved/model/exact_model.json",
    "outputs/compute_circles_h1p0514/data/C0.npz",
    "outputs/compute_circles_h1p0514/data/C1.npz",
    "outputs/compute_circles_h1p0514/data/C2.npz",
    "outputs/compute_circles_h1p0514/data/C_NS.npz",
    "outputs/compute_circles_h1p0514/data/normal_rates.json",
)
OUTPUTS = (
    "outputs/tab01_common_circles/data/table01.csv",
    "outputs/tab01_common_circles/data/table01.tex",
)
PAPER_FIGURES = {}

CIRCLES = ("C_NS", "C0", "C1", "C2")
LATEX_NAMES = MappingProxyType({"C_NS": r"$C_{\mathrm{NS}}$", "C0": r"$C_0$", "C1": r"$C_1$", "C2": r"$C_2$"})


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of Table 1: the choice of 1-beta of the upstream circles and the numbers of printed digits."""

    one_minus_beta: str = "runtime"  # must match the upstream circles
    rho_decimals: int = 8
    rate_digits: int = 3  # decimals of the rate mantissa

    def __post_init__(self):
        """Check that 1-beta is 'runtime' or 'literal'."""
        super().__post_init__()
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:tab01:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")


def format_rate(value, digits=3):
    """Return ``value`` in LaTeX scientific notation with explicit sign and ``digits`` decimals in the mantissa.

    For example 0.06086 becomes '+6.086' followed by the LaTeX times sign and 10^{-2}.
    """
    mantissa, exponent = f"{value:+.{digits}e}".split("e")
    return f"{mantissa}\\times10^{{{int(exponent)}}}"


def format_rate_plain(value, digits=3):
    """Return ``value`` in plain scientific notation with explicit sign, for example '+6.086e-2'."""
    mantissa, exponent = f"{value:+.{digits}e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def run(options=None):
    """Write Table 1 as CSV and LaTeX from the shared circles and check every printed entry.

    For each circle the table lists rho_P = omega/pi and the leading normal rate per P return. Returns
    the ``ScriptResult``; a quick run checks the rotation numbers but only records the rates.
    """
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = model_spec(model, options.one_minus_beta)
    reference = ctx.reference()
    rates = json.loads(ctx.input("outputs/compute_circles_h1p0514/data/normal_rates.json").read_text())
    rows = []
    for name in CIRCLES:
        pair = load_circle_pair(ctx.input(f"outputs/compute_circles_h1p0514/data/{name}.npz"), label=name)
        rate_row = [r for r in rates["rows"] if r["label"] == name][0]
        table = rate_row["table_leading_rate"]
        rows.append(dict(circle=name, omega=pair.omega, rho_P=pair.rho_p, h_hex=pair.h.hex(),
                         leading_rate=table["value"], rank2_mean=table["rank2_mean"], horizon=table["horizon"],
                         phase=table["phase"], spread=rate_row["leading_rate_spread_over_trials"],
                         classification=rate_row["classification"]))
        ctx.check(check_equal(f"{name}: h of the circle file", pair.h.hex(), H_COMMON.hex(),
                              "Table 1 caption (h = 1.0514e-6)"))
    csv = ["circle,omega,rho_P,leading_normal_rate_per_P,rank2_mean_per_P,horizon,phase,"
           "leading_rate_spread_over_trials,classification"]
    csv += [f"{r['circle']},{r['omega']!r},{r['rho_P']!r},{r['leading_rate']!r},{r['rank2_mean']!r},{r['horizon']},"
            f"{r['phase']!r},{r['spread']!r},{r['classification']}" for r in rows]
    ctx.save_text("table01.csv", "\n".join(csv) + "\n")
    body = [f"{LATEX_NAMES[r['circle']]} & ${r['rho_P']:.{options.rho_decimals}f}$ & "
            f"${format_rate(r['leading_rate'], options.rate_digits)}$\\\\" for r in rows]
    tex = ["\\begin{table}[htbp]", "\\centering\\small",
           "\\caption{Four period-two circles for $A$ at $h=1.0514\\times10^{-6}$.", "Rotation numbers and "
           "normal Lyapunov exponents are per iteration of $P=G^2$.}", "\\label{tab:asym-common-circles}",
           "\\begin{tabular}{@{}lcc@{}}", "\\toprule",
           "Circle & $\\rho_P=\\omega/\\pi$ & $\\widehat\\lambda_{\\perp,1}^{(P)}$\\\\", "\\midrule",
           *body, "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    ctx.save_text("table01.tex", "\n".join(tex) + "\n")

    source = reference["source"]
    ctx.check(info("tabulated trial (upstream table_leading_rate)", [rows[0]["horizon"], rows[0]["phase"]],
                   "compute_circles_h1p0514 Options.table_horizon / table_phase"))
    if not options.quick:
        trial = reference["paper_trial"]
        ctx.check(check_equal("tabulated trial: discarded and measured P returns, phase",
                              [rates["options"]["pull"], rows[0]["horizon"], rows[0]["phase"]],
                              [trial["pull"], trial["horizon"], trial["phase"]], trial["source"]))
    for r, line in zip(rows, body):
        name = r["circle"]
        ctx.check(check_rounds_to(f"{name}: rho_P", r["rho_P"], reference["rho_P"][name], source))
        if options.quick:
            ctx.check(info(f"{name}: leading normal rate (quick horizon {r['horizon']})", r["leading_rate"]))
            continue
        ctx.check(check_rounds_to(f"{name}: leading normal rate", r["leading_rate"],
                                  reference["leading_normal_rate"][name], source),
                  check_equal(f"{name}: generated LaTeX row", line, reference["printed_rows"][name], source,
                              mode="exact"),
                  info(f"{name}: rank-two mean rate (same trial)", r["rank2_mean"],
                       f"rounds to {format_rate_plain(r['rank2_mean'])}"))
    ctx.check(check_true("C_NS is the only circle with a positive leading rate",
                         [r["leading_rate"] > 0 for r in rows] == [True, False, False, False],
                         "Section 7.2 (C0, C1, C2 attracting; C_NS a saddle)"))
    ctx.note(rows=rows)
    return ctx.finish(model_binding(spec, model))
