"""Table 1: return rotations and leading normal rates of the four circles at h = 1.0514e-6.

Paper
-----
main.tex, Sections 7.1 and 7.2, label ``tab:asym-common-circles``: for C_NS, C0, C1,
C2 the return rotation rho_P = omega/pi and the leading normal rate
lambda_perp,1^(P) per P = G^2 return.

Computation
-----------
No new numerics. The circle pairs and normal-rate trials come from the shared
workflow ``compute_circles_h1p0514`` (A_sym Newton correction at h = H_COMMON and
weighted-Birkhoff normal rates). The table entry is

    rho_P             = omega / pi                          (8 decimals)
    lambda_perp,1^(P) = ``table_leading_rate`` of compute_circles_h1p0514
                        normal_rates.json: the first weighted QR rate of the
                        trial that discards 100,000 P returns and measures
                        10^7 P returns from phase 0 (4 significant digits,
                        explicit sign)

There is a single definition of the tabulated trial: the upstream options
``table_horizon`` / ``table_phase`` of compute_circles_h1p0514 (its defaults, checked
bit for bit against the saved 10^7-iteration runs there). This workflow checks the trial against reference/printed_values/tab01_common_circles.json
``paper_trial``.

Inputs
------
Upstream outputs/compute_circles_h1p0514/data/{C_NS,C0,C1,C2}.npz and normal_rates.json.

Outputs
-------
data/table01.csv    circle, omega, rho_P, leading rate, rank-two mean, trial spread
data/table01.tex    the LaTeX table in the layout of main.tex

Evidence: REPRODUCIBLE_FLOATING_POINT.
"""

import json
from dataclasses import dataclass
from types import MappingProxyType

from rmsprop_dynamics.constants import H_COMMON
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.checkpoints import load_circle_pair
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.verification import check_equal, check_rounds_to, check_true, info
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "tab01_common_circles"
TITLE = "Table 1: rho_P and leading normal rates of C_NS, C0, C1, C2 at h = 1.0514e-6"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/model/exact_model.json",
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
    """Options of the Table 1 workflow.

    Fields
    ------
    one_minus_beta   'runtime' or 'literal'; must match the upstream circles
                     (recorded in the model binding; 'runtime' = 1.0-0.98)
    rho_decimals     decimals of rho_P (8)
    rate_digits      decimals of the rate mantissa (3)
    """

    one_minus_beta: str = "runtime"
    rho_decimals: int = 8
    rate_digits: int = 3

    def __post_init__(self):
        super().__post_init__()
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:tab01:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")


def format_rate(value, digits=3):
    """LaTeX scientific notation with explicit sign.

    Inputs: value (float), digits (mantissa decimals, 3).
    Outputs: str such as '+6.086\\times10^{-2}'.
    """
    mantissa, exponent = f"{value:+.{digits}e}".split("e")
    return f"{mantissa}\\times10^{{{int(exponent)}}}"


def format_rate_plain(value, digits=3):
    """Plain scientific notation with explicit sign.

    Inputs: value (float), digits (mantissa decimals, 3).
    Outputs: str such as '+6.086e-2'.
    """
    mantissa, exponent = f"{value:+.{digits}e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def run(options=None):
    """Assemble Table 1 from the shared circle outputs and verify every entry."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, options.one_minus_beta)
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
           "\\caption{Four circle pairs for $A_{\\mathrm{sym}}$ at", "$h=1.0514\\times10^{-6}$. "
           "The normal rates are per $P=G^2$ return.}", "\\label{tab:asym-common-circles}",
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
                         "main.tex Section 7.2 (C0, C1, C2 attracting; C_NS a saddle)"))
    ctx.note(rows=rows)
    return ctx.finish(model_binding(spec, model))
