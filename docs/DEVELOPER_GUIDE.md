# Developer guide

This guide explains how the code is organized, so that each piece can be read on its own and extended in the same style. In this code:

- inputs are validated, with defaults;
- results carry a schema;
- each figure or table has one script, which declares the files it reads and writes and saves them with SHA-256 manifests.

## Layout

| Path | Contents |
|---|---|
| `src/rmsprop_dynamics/` | The library. Importing it has no side effects. |
| `scripts/<group>/<name>.py` | One script per figure, table or shared computation, in folders by part of the paper: `period_two`, `circles_and_tori`, `routes_to_chaos`, `surveys`, `extensions` (dimensions two, four and five, learning-rate schedules) and `adam`. [`scripts/README.md`](../scripts/README.md) lists every script with the files it reads and writes. |
| `inputs/saved/` | Saved inputs, each with its SHA-256 and what it contains (`PROVENANCE.md`). |
| `reference/paper_figures/` | The paper's own figure PDFs, used for visual comparison. |
| `reference/printed_values/<name>.json` | The numbers printed in the paper, and values of the saved computations, that script `<name>` is checked against, each with its source. |
| `outputs/<name>/` | What script `<name>` writes (git-ignored); `outputs/quick/<name>/` for a quick run. |
| `outputs/figure_comparison/` | What `reproduce.py figures-compare` writes: each regenerated figure next to the paper's, indexed in `INDEX.md`. |
| `tests/` | pytest. |

## Documentation

`tests/test_docstrings.py` checks the length limits, that every module and public top-level function has a docstring, and that docstrings and comments contain no LaTeX labels or divider banners, for `src/`, `scripts/`, `explore/`, `maintainers/` and `reproduce.py`.

- **Modules.** A docstring of one to a few lines saying what the module holds. The formulas a module implements are written once, in that module, in plain text; other modules refer to it. At most 30 lines.
- **Functions, methods and classes.** Every definition has a docstring, also a private helper, a nested function, a `__post_init__` and a test. The first sentence says what the definition is for: what a function returns or does, what a class holds, what a test checks. Further lines give what the names and the signature do not say: the meaning and shapes of the arguments and of the result, units (per step of G or per return of P), how the result is computed, or an operation order on which the last bits of the paper's arrays depend. At most 15 lines, and one line where that is enough.
- **Options and results.** A dataclass field whose meaning is not clear from its name has a short comment on its line; the class docstring does not repeat them.
- **Scripts.** The docstring names the paper item, says what is computed and from what, and gives the main settings. `INPUTS` and `OUTPUTS` are not repeated in it.
- **Comments.** A comment says in plain words what the next few lines do, or why an operation order is fixed. No divider banners, no commented-out code.
- **References.** Cite the paper by its section, figure, table or equation number, never by a LaTeX label.

**Other rules**

*Validation and parameters*
- Inputs are validated with `rmsprop_dynamics.errors.require(cond, 'rmsprop_dynamics:<area>:<Id>', msg)`, never a bare `assert` (which disappears under `python -O`).
- Options are frozen dataclasses validated in `__post_init__`. In a script, their defaults are the settings of the paper. In the library, a docstring says whether the defaults are the paper's settings or short settings for tests, and which script passes the paper's settings.
- Map parameters are passed explicitly (through `RMSPropMapSpec` or as explicit kernel arguments), never read from module globals. Module-level constants are immutable (tuples, `MappingProxyType`). No module monkey-patches another.

*Results*
- Results are frozen dataclasses deriving from `rmsprop_dynamics.results.ResultBase`, with `schema = 'rmsprop-<object>-v1'` and a `history` of iterations.
- Arrays stored in a result go through `freeze()`; use `freeze(x, dtype=None)` for integer or complex arrays.
- A flag such as `converged` means exactly what its docstring says.

*Kernels*
- Kernels live in `kernels/` and use `kernels._jit.jit` or `jit_parallel` (`fastmath=False`, `error_model='numpy'`, `cache=True`).
- Arithmetic is scalar and written out explicitly, in the operation order of the saved computations.
- Thread counts are set with `kernels._jit.numba_threads`.
- The FMA intrinsic `kernels._jit.llvm_fma` may be used only in the opt-in kernels with fused multiply-adds.

*Shared helpers*
- NumPy complex products that raise spurious Accelerate flags are wrapped in `numerics.fp_flags_silenced()` and followed by `numerics.require_finite`.
- DP is formed with `model.maps.rmsprop_return_jacobian`.
- Circle Fourier evaluation uses `circles.fourier`.

*Tests*
- The kernels of `kernels/trajectories.py`, `kernels/sweeps.py` and `kernels/adam.py` and the survey, low-dimensional and block-extension kernels have pure-Python twins in `kernels/reference.py` or a topic module `kernels/reference_<topic>.py`, and a test checks, on short runs, that kernel and twin agree bit for bit.
- Tests check that these kernels are FMA-free (`_jit.fma_instructions`). Opt-in FMA kernels get a positive-control test instead.
- The QR kernels of `kernels/lyapunov_qr.py`, `atlases.state_tail`, `atlases.tail_recurrence` and `survey_adam.adam_state_tail` have no twin and no FMA test; `lyapunov_qr.g_step` is compared with the explorer in `tests/test_explore_spectrum.py`.

## Script contract

A script is `scripts/<group>/<name>.py`, with its printed values in `reference/printed_values/<name>.json`. Names start with the paper item: `fig05_...`, `figSM06_...`, `tab01_...`, `tabSM07_...`; `text_...` for a number quoted in the text; `compute_...` for data that several figures or tables use.

**What the script defines** (see `scripts/extensions/fig13_fixed_learning_rate.py` for a complete example):

```python
SCRIPT_ID = "<name>"                      # the file name without .py
TITLE = "Figure N: ..."
INPUTS = (                                  # every file the script reads
    "inputs/saved/model/exact_model.json",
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

def run(options=None) -> ScriptResult:
    ctx = ScriptContext(__file__, SCRIPT_ID, options or Options(), INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    pair = load_circle_pair(ctx.input("outputs/compute_circles_h1p0514/data/C0.npz"))
    ...                                     # compute with library functions
    ctx.save_npz(...); ctx.save_figure(...) # outputs are recorded with hashes
    ctx.check(...)                          # verification.Check objects
    return ctx.finish(model_binding(spec, model))
```

**Rules for scripts**
- **Declared files only.** Every file is opened with `ctx.input("<path as in INPUTS>")` (or `ctx.saved("<path under inputs/saved>")`) and written with `ctx.save_*`. Opening or writing a file that is not declared is an error. In a full run, `finish` records a failed check if a declared file was not read or not written. `reproduce.py` runs first the scripts whose outputs appear in INPUTS.
- **Validate early.** Validate every option in `Options.__post_init__`. `ScriptContext` deletes the previous outputs of the script when it starts, so an invalid option discovered later would destroy the last good outputs.
- **Checks must be able to fail.** A condition that the code already enforces with `require` is recorded as `info`, not as a passing check. A statistical band must come from the printed values or another independent source, never from the same run.
- **Numbers belong in options or printed values.** Caption values, values of the saved computations and pass/fail bounds live in `reference/printed_values/<name>.json` (with a `source` for each group) or in documented `Options` fields, never as literals in the body of the script.
- **The 1-beta choice is explicit.** Where a script lets the binary64 value of 1-beta vary, it is a documented option (`'runtime'` or `'literal'`); otherwise the script or the library function it calls states which value it uses.
- **Quick mode** (`options.quick`) must finish in seconds to about a minute. It verifies only configuration values and non-chaotic checks.
- **Printed values** (numbers printed in the paper, values recorded with the saved computations, content hashes of the saved arrays) go in `reference/printed_values/<name>.json`, each with its source. The repository never reads files outside itself at run time.
- **Plotting** reproduces the printed figure, including every label, font, colour, inset and title. Use `plotting.style.apply_style(preset, options.style)`.
- **Index.** After changing INPUTS or OUTPUTS, run `python reproduce.py index` to rewrite `scripts/README.md`; a test checks that it is current.

## Data passed between scripts

Defined in `rmsprop_dynamics.io.checkpoints`:

- **Circle pair `.npz`.** Keys `K1`, `K2` (each `(M,6)` on `theta_j = 2 pi j/M`), `omega` (radians) and `h`. The pair satisfies `G(K1(t)) = K2(t+omega)` and `G(K2(t)) = K1(t+omega)`.
- **Torus `.npz`.** Keys `K` (`(n1,n2,6)`), `Omega` (`(2,)`, radians per P return) and `h`.

The `compute_` scripts write the data that several figures and tables use. Their files, and which scripts read them, are listed in [`scripts/README.md`](../scripts/README.md). Notes:

- `compute_primary_circles`: circle pairs corrected at the learning rate of each starting guess. `h0p5579_route_B.npz` is the independent cross-check from the Neimark–Sacker point.
- `compute_adam_atlas`, `compute_adam_gallery`: files with `_fma` in the name hold the results with fused multiply-adds; read the galleries with `rmsprop_dynamics.kernels.adam.load_gallery`.

## Two arithmetics

The reference arithmetic is FMA-free binary64. Several arrays behind the paper's chaotic sweeps were computed with fused multiply-adds, as NumPy's einsum on arm64 and Accelerate's `x @ A.T` do. Their single-trajectory numbers cannot be reproduced without the same rounding.

Where this matters, an opt-in mode (`fp_contract='fma'`, `matvec_order='blas_fma_chain'` or `matvec='einsum_fma'`) emulates that rounding with explicit `fma` calls, so that the arrays behind the paper are reproduced bit for bit. Checks made in that mode are decisive. Checks of the FMA-free result against those arrays are non-decisive warnings, and statistical checks decide instead.
