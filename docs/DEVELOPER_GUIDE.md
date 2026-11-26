# Developer guide

This guide explains how the code is organized, so that each piece can be read on its own and extended in the same style. The style follows the MATLAB codes of J. D. Mireles-James for the parameterization method and continuation (see [REFERENCES.md](REFERENCES.md)):

- functions state their inputs and outputs openly;
- inputs are validated, with defaults;
- results carry a schema;
- workflows are functions that save versioned outputs with SHA-256 manifests.

## Layout

| Path | Contents |
|---|---|
| `src/rmsprop_dynamics/` | The library. Importing it has no side effects. |
| `workflows/<group>/<id>/` | One workflow per figure, table or shared computation, grouped as in the paper: `period_two`, `circles_and_tori`, `routes_to_chaos`, `surveys`, `extensions` (dimensions two, four and five, learning-rate schedules) and `adam`. |
| `inputs/frozen/` | Saved inputs, each with a SHA-256 and its origin (`PROVENANCE.md`). |
| `reference/paper_figures/` | The paper's own figure PDFs, used for visual comparison. |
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
- Options are frozen dataclasses whose defaults equal the legacy values, validated in `__post_init__`.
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

## Workflow contract

Each workflow folder contains `workflow.py`, `README.md` and `reference_values.json`.

**What `workflow.py` defines** (see `scripts/extensions/fig13_fixed_learning_rate.py` for a complete example):

```python
WORKFLOW_ID = "<folder name>"
TITLE = "Figure N: ..."
REQUIRES = ("<upstream id>", ...)          # run first by reproduce.py
PAPER_FIGURES = {"out.pdf": "<asset path under reference/paper_figures>"}

@dataclass(frozen=True)
class Options(BaseOptions):                 # every former magic number is a documented field
    ...

def run(options=None) -> WorkflowResult:
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options)
    model = load_exact_model(ctx.exact_model_path())
    ...                                     # compute with library functions
    ctx.save_npz(...); ctx.save_figure(...) # outputs are recorded with hashes
    ctx.check(...)                          # verification.Check objects
    return ctx.finish(model_binding(spec, model))
```

**Rules for workflows**
- **Validate early.** Validate every option in `Options.__post_init__`. `WorkflowContext` deletes the previous outputs of the workflow when it starts, so an invalid option discovered later would destroy the last good outputs.
- **Checks must be able to fail.** A condition that the code already enforces with `require` is recorded as `info`, not as a passing check. A statistical band must come from `reference_values.json` or another independent source, never from the same run.
- **Numbers belong in options or references.** Caption values, legacy values and pass/fail bounds live in `reference_values.json` (with a `source` for each group) or in documented `Options` fields, never as literals in the workflow body.
- **The 1-beta choice is explicit.** Workflows that evaluate the RMSProp map expose the binary64 choice of 1-beta (`'runtime'` or `'literal'`) as a documented option whose default is the legacy choice.
- **Quick mode** (`options.quick`) must finish in seconds to about a minute. It verifies only configuration values and non-chaotic checks.
- **Upstream outputs** are read with `ctx.upstream('<id>')`, which returns that workflow's output folder.
- **Reference values** (numbers printed in the paper, values from legacy receipts, content hashes of legacy arrays) go in `reference_values.json`, each with its source. The standalone repository must never read the legacy project at run time.
- **Plotting** reproduces the published figure, including any label, font, colour, inset or title that was previously added by editing the PDF file. Use `plotting.style.apply_style(preset, options.style)`.

**What the folder `README.md` states:**
- the paper figure number, label and asset;
- the computation (equations and parameters);
- inputs, outputs and approximate runtime (full and quick);
- the reference values and their verification modes;
- the evidence level;
- the legacy source files.

## Data contracts between workflows

Defined in `rmsprop_dynamics.io.checkpoints`:

- **Circle pair `.npz`.** Keys `K1`, `K2` (each `(M,6)` on `theta_j = 2 pi j/M`), `omega` (radians) and `h`. The pair satisfies `G(K1(t)) = K2(t+omega)` and `G(K2(t)) = K1(t+omega)`.
- **Torus `.npz`.** Keys `K` (`(n1,n2,6)`), `Omega` (`(2,)`, radians per P return) and `h`.

The outputs of the workflows that others build on (under `outputs/<id>/paper/data/`) are:

| Workflow | Files | Notes |
|---|---|---|
| `scripts/circles_and_tori/compute_circles_h1p0514` | `C_NS.npz`, `C0.npz`, `C1.npz`, `C2.npz` (circle pairs at `H_COMMON`); `normal_rates.json`; `invariance.json`; `basin_screen.json`; `basin_screen_orbits.npz` | |
| `scripts/circles_and_tori/compute_primary_circles` | `D_0003.npz`, `A_0009.npz`, `A_0011.npz`, `A_0055.npz`; `D_0003_route_B.npz`; `primary_circles.json` | Circle pairs corrected under A_sym at their record h. `D_0003_route_B.npz` is the independent cross-check from the Neimark–Sacker point. |
| `scripts/circles_and_tori/compute_tori_h1p0514` | `attracting_torus.npz`, `saddle_torus.npz` (torus contract); `correction.json`; `quality.json`; `normal_rates.json`; `sections.npz` | |
| `scripts/adam/compute_adam_circles` | `adam_branch_A_0055.npz`, `adam_branch_A_0011.npz` (continuation branches in beta1); `adam_small_momentum.npz` (beta1 = 0.01, 0.02 circles); `adam_circles.json` | |
| `scripts/adam/compute_adam_atlas` | `adam_atlas.npz` (FMA-free); `adam_atlas_legacy_clang.npz` (legacy arithmetic); `atlas_counts.json` | |
| `scripts/adam/compute_adam_gallery` | `adam_gallery.npz`, `adam_ftle_scan.npz` (FMA-free); `*_legacy_clang.npz` (legacy arithmetic); `panel_statistics.json` | Read with `rmsprop_dynamics.kernels.adam.load_gallery`. |

## Two arithmetics

The reference arithmetic is FMA-free binary64. For chaotic sweeps, several published arrays came from binaries or libraries that fused multiply-adds: Apple clang's default contraction, NumPy's einsum on arm64 and Accelerate's `x @ A.T`. Their single-trajectory numbers cannot be reproduced without the same rounding.

Where this matters, an opt-in mode (`fp_contract='legacy_clang'`, `matvec_order='blas_fma_chain'` or `matvec='einsum_legacy'`) emulates the legacy rounding with explicit `fma` calls. It exists only to show that the published arrays are reproduced bit for bit. Checks made in that mode are decisive. Checks of the FMA-free result against legacy bytes are non-decisive warnings, and statistical checks decide instead.
