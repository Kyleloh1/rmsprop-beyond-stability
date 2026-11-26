# Table SM3, individual Lyapunov estimates

Recomputes the d=3 and Adam entries and reads the d=2 and d=4/5 results from the corresponding workflows. Estimates are per one-step map, with window counts in the stated units.

Run `python reproduce.py run individual_lyapunov_table` for the manuscript settings. The receipt records input hashes and verification results.

## Manuscript protocol (`reproduce.py run`)

- **d = 3** (`h = 1.06e-6`, Figure 7). Four starts, the zero-memory start `X = (0.3, 0.4, -0.3)`, `W = 0` and three starts shifted by `1e-6` in one spatial coordinate, each discard 250,000 iterates of `P`, warm up the QR frame for 10^4 iterates of `P` and measure over 10^7 iterates of `P` in ten blocks of 10^6 (Section SM3.5). The full run also measures 2 x 10^8 iterates of `P` in 20 blocks at `h = 1.06e-6`, `1.0536e-6` and `1.0539e-6` for the Table SM7 persistence statement.
- **d = 2.** 500,000 discarded and 10^7 measured iterates of `G` for the purple start, read from `d2_coexistence` (`data/d2_portrait_long.npz`).
- **d = 4, 5.** 100,000 discarded and 10^7 measured iterates of `G` at `h = 1.06e-6`, read from `d4_d5`.
- **Adam** (`h = 1.92e-6`, `beta1 = 0, 0.01, 0.02`). 100,000 discarded and 10^7 measured iterates of `G_beta1` from `X = (0.3, 0.4, -0.3)`, `M = W = 0`, compared bit for bit with the saved 10^7-iteration arrays.
