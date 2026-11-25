# Table SM7 numerical inventory

Run `python reproduce.py paper sm7_saved_evidence` from the repository root.
The workflow uses the exact symmetric matrix `A_sym` with one-step map `G` and return `P = G²`.

- At the first primary-circle doubling, read the saved normal-rate signs and line holonomy. Recompute exchange and return defects for the saved 2-fold circle at `h = 0.9950e-6`.
- At `h = 1.055e-6`, recompute off-grid exchange and return defects on both components of all eight saved numerical circles. Sample the pairwise distances and compare the return rotations of `C2` and `C2_x2`. The fold-partner labels come from continuation records.
- At `h = 1.0536e-6` and `1.0539e-6`, check the saved leading QR blocks at the 100-million and 200-million additional-return checkpoints. Recompute the last two saved 32-return trajectory links at each learning rate. These runs used selected physical ray starts.
- For the later sequence, compute the two mean exponents from archived QR blocks in each bracket and locate the first sampled parameter on the fine scan for which all ten leading blocks are positive. The archived carried scans start from the earlier nonzero-memory base trajectory. Figure 8 uses the manuscript's zero-memory start through the separate `q3_doubling_cascade` workflow.

The archived calculations and fresh replays are floating-point evidence. The workflow starts from saved numerical centers and scan records. It does not repeat the continuation searches or the full trajectory histories. See the [Table SM7 coverage notes](../../../docs/APPENDIX_A_POINTERS.md) and [frozen input provenance](../../../inputs/frozen/PROVENANCE.json).
