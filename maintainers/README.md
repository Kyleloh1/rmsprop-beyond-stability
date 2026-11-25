# Maintainer scripts

These scripts were used to build the committed inputs and reference values from the authors' private working project. They are kept so that the origin of every frozen file and every reference value can be traced. A user of this repository does not need them, and cannot run them without that project.

| Script | What it writes | Needs |
|---|---|---|
| `build_frozen_inputs.py` | The September frozen input set and its provenance. Use an isolated copy when consulting this historical builder. | `RMSPROP_LEGACY_ROOT` set to the private project |
| `reference_builders/build_reference_values_*.py` | the `reference_values.json` of the workflows, from legacy receipts, legacy arrays and the 2026-09-30 manuscript text. Each builder computes hashes and summaries with NumPy, `json` and `hashlib` only, without importing `rmsprop_supp`. Run with `--check` to compare with the committed files | `RMSPROP_LEGACY_ROOT` |
| `reference_builders/paper_assets_2026_09_30.py` | records which manuscript figures were replaced on 2026-09-30 | `RMSPROP_LEGACY_ROOT` |
| `history/paper_figures_2026_09_30.py` | A record of the driver that regenerated 20 figures for the September 30 manuscript. To run it, use `scripts/paper_figures_2026_09_30.py` from the corresponding historical checkout. | The September workflows and reference assets |

The reference values of the submitted manuscript are written directly into each workflow's `reference_values.json`, with the source given as `manuscript main.tex, <place>` or `manuscript supplement.tex, <place>`.
