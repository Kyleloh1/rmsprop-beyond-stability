# Developer guide

This guide explains how the code is organized, so that each piece can be read on its own and extended in the same style. The style follows the MATLAB codes of J. D. Mireles-James for the parameterization method and continuation (see [REFERENCES.md](REFERENCES.md)):

- functions state their inputs and outputs openly;
- inputs are validated, with defaults;
- results carry a schema;
- each figure or table has one script, which declares the files it reads and writes and saves them with SHA-256 manifests.

## Layout

| Path | Contents |
|---|---|
| `src/rmsprop_dynamics/` | The library. Importing it has no side effects. |
| `scripts/<group>/<name>.py` | One script per figure, table or shared computation, in folders by part of the paper: `period_two`, `circles_and_tori`, `routes_to_chaos`, `surveys`, `extensions` (dimensions two, four and five, learning-rate schedules) and `adam`. Notes on each script are in `<name>.md` beside it. [`scripts/README.md`](../scripts/README.md) lists every script with the files it reads and writes. |
| `inputs/frozen/` | Saved inputs, each with a SHA-256 and its origin (`PROVENANCE.md`). |
| `reference/paper_figures/` | The paper's own figure PDFs, used for visual comparison. |
| `reference/printed_values/<name>.json` | The numbers printed in the paper (and values from earlier runs) that script `<name>` is checked against, each with its source. |
| `outputs/<name>/` | What script `<name>` writes (git-ignored); `outputs/quick/<name>/` for a quick run. |
| `tests/` | pytest. |

## Library documentation contract

The contract is enforced by `tests/test_docstrings.py`.

**Module docstring.** Every numerical module (in `model`, `kernels`, `ensemble`, `circles`, `tori`, `period_two` or `diagnostics`) starts with a docstring stating what the module computes, followed by these sections:

```
Equations      the formulas implemented (plain text)
Conventions    state order, F (code) = G (paper), P = G o G, Fourier ordering, grid, units (per G / per P)
Arithmetic     binary64 statement; operation order when it matters; any FMA emulation
Not claimed    "floating-point only; no interval enclosure"
Legacy source  RMSProp-Dynamics file:function(s) the module replaces
```

**Public function docstring.** Every public function has a docstring with these sections:

```
One-line summary.

Inputs         name : shape/type, meaning, units/convention
Outputs        what is returned (result dataclass and its fields, or array shapes)
Equations      when the function implements a formula not already in the module docstring
```

A function adds its own `Conventions`, `Arithmetic` or `Legacy source` section when it differs from the module docstring. Pure-Python twins in `kernels/reference*.py` may instead start with `Twin of <kernel>`.

**Public class docstring.** Public dataclasses (options and results) list their fields under a `Fields` section, giving each option's default and meaning.

**Other rules**

*Validation and parameters*
- Inputs are validated with `rmsprop_dynamics.errors.require(cond, 'rmsprop_dynamics:<area>:<Id>', msg)`, never a bare `assert` (which disappears under `python -O`).
- Options are frozen dataclasses validated in `__post_init__`. In a script, their defaults are the settings of the paper; in the library, the legacy values unless stated.
- Map parameters are passed explicitly (through `RMSPropMapSpec` or as explicit kernel arguments), never read from module globals. Module-level constants are immutable (tuples, `MappingProxyType`). No module monkey-patches another.

*Results*
- Results are frozen dataclasses deriving from `rmsprop_dynamics.results.ResultBase`, with `schema = 'rmsprop-<object>-v1'` and a `history` of iterations.
- Arrays stored in a result go through `freeze()`; use `freeze(x, dtype=None)` for integer or complex arrays.
- A flag such as `converged` means exactly what its docstring says.

*Kernels*
- Kernels live in `kernels/` and use `kernels._jit.jit` or `jit_parallel` (`fastmath=False`, `error_model='numpy'`, `cache=True`).
- Arithmetic is scalar and written out explicitly, in the legacy operation order.
- Thread counts are set with `kernels._jit.numba_threads`.
- The FMA intrinsic `kernels._jit.llvm_fma` may be used only in opt-in legacy-arithmetic kernels.

*Shared helpers*
- NumPy complex products that raise spurious Accelerate flags are wrapped in `numerics.fp_flags_silenced()` and followed by `numerics.require_finite`.
- DP is formed with `model.maps.rmsprop_return_jacobian`.
- Circle Fourier evaluation uses `circles.fourier`.

*Tests*
- Every kernel has a pure-Python twin in `kernels/reference.py` or a topic module `kernels/reference_<topic>.py`.
- A test checks, on short runs, that kernel and twin agree bit for bit.
- Another test checks that the kernel is FMA-free (`_jit.fma_instructions`). Opt-in FMA kernels get a positive-control test instead.

## Script contract

A script is `scripts/<group>/<name>.py`, with `<name>.md` beside it and `reference/printed_values/<name>.json`. Names start with the paper item: `fig05_...`, `figSM06_...`, `tab01_...`, `tabSM07_...`; `text_...` for a number quoted in the text; `compute_...` for data that several figures or tables use.

**What the script defines** (see `scripts/extensions/fig13_fixed_learning_rate.py` for a complete example):

```python
WORKFLOW_ID = "<name>"                      # the file name without .py
TITLE = "Figure N: ..."
INPUTS = (                                  # every file the script reads
    "inputs/frozen/model/exact_model.json",
    "outputs/compute_circles_h1p0514/data/C0.npz",
)
OUTPUTS = (                                 # every file it writes
    "outputs/<name>/data/....npz",
    "outputs/<name>/figures/....pdf",
)
PAPER_FIGURES = {"out.pdf": "<asset path under reference/paper_figures>"}

@dataclass(frozen=True)
class Options(BaseOptions):                 # defaults = the paper's settings; every number is a documented field
    ...

def run(options=None) -> WorkflowResult:
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options or Options(), INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    pair = load_circle_pair(ctx.input("outputs/compute_circles_h1p0514/data/C0.npz"))
    ...                                     # compute with library functions
    ctx.save_npz(...); ctx.save_figure(...) # outputs are recorded with hashes
    ctx.check(...)                          # verification.Check objects
    return ctx.finish(model_binding(spec, model))
```

**Rules for scripts**
- **Declared files only.** Every file is opened with `ctx.input("<path as in INPUTS>")` (or `ctx.frozen("<path under inputs/frozen>")`) and written with `ctx.save_*`. Opening or writing a file that is not declared is an error. In a full run, `finish` records a failed check if a declared file was not read or not written. `reproduce.py` runs first the scripts whose outputs appear in INPUTS.
- **Validate early.** Validate every option in `Options.__post_init__`. `WorkflowContext` deletes the previous outputs of the script when it starts, so an invalid option discovered later would destroy the last good outputs.
- **Checks must be able to fail.** A condition that the code already enforces with `require` is recorded as `info`, not as a passing check. A statistical band must come from the printed values or another independent source, never from the same run.
- **Numbers belong in options or printed values.** Caption values, legacy values and pass/fail bounds live in `reference/printed_values/<name>.json` (with a `source` for each group) or in documented `Options` fields, never as literals in the body of the script.
- **The 1-beta choice is explicit.** Scripts that evaluate the RMSProp map expose the binary64 choice of 1-beta (`'runtime'` or `'literal'`) as a documented option.
- **Quick mode** (`options.quick`) must finish in seconds to about a minute. It verifies only configuration values and non-chaotic checks.
- **Printed values** (numbers printed in the paper, values from legacy receipts, content hashes of legacy arrays) go in `reference/printed_values/<name>.json`, each with its source. The repository never reads the legacy project at run time.
- **Plotting** reproduces the published figure, including any label, font, colour, inset or title that was previously added by editing the PDF file. Use `plotting.style.apply_style(preset, options.style)`.
- **Index.** After changing INPUTS or OUTPUTS, run `python reproduce.py index` to rewrite `scripts/README.md`; a test checks that it is current.

**What `<name>.md` states:**
- the paper figure number, label and asset;
- the computation (equations and parameters);
- approximate runtime (full and quick);
- the reference values and their verification modes;
- the evidence level;
- the legacy source files.

## Data passed between scripts

Defined in `rmsprop_dynamics.io.checkpoints`:

- **Circle pair `.npz`.** Keys `K1`, `K2` (each `(M,6)` on `theta_j = 2 pi j/M`), `omega` (radians) and `h`. The pair satisfies `G(K1(t)) = K2(t+omega)` and `G(K2(t)) = K1(t+omega)`.
- **Torus `.npz`.** Keys `K` (`(n1,n2,6)`), `Omega` (`(2,)`, radians per P return) and `h`.

The `compute_` scripts write the data that several figures and tables use. Their files, and which scripts read them, are listed in [`scripts/README.md`](../scripts/README.md). Notes:

- `compute_primary_circles`: circle pairs corrected under A_sym at their record h. `D_0003_route_B.npz` is the independent cross-check from the Neimark–Sacker point.
- `compute_adam_atlas`, `compute_adam_gallery`: files with `_legacy_clang` in the name hold the legacy-arithmetic results; read the galleries with `rmsprop_dynamics.kernels.adam.load_gallery`.

## Two arithmetics

The reference arithmetic is FMA-free binary64. For chaotic sweeps, several published arrays came from binaries or libraries that fused multiply-adds: Apple clang's default contraction, NumPy's einsum on arm64 and Accelerate's `x @ A.T`. Their single-trajectory numbers cannot be reproduced without the same rounding.

Where this matters, an opt-in mode (`fp_contract='legacy_clang'`, `matvec_order='blas_fma_chain'` or `matvec='einsum_legacy'`) emulates the legacy rounding with explicit `fma` calls. It exists only to show that the published arrays are reproduced bit for bit. Checks made in that mode are decisive. Checks of the FMA-free result against legacy bytes are non-decisive warnings, and statistical checks decide instead.
