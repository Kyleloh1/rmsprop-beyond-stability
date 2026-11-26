# Figure SM1, Lyapunov exponent protocols

Recomputes the short- and long-window finite-time exponent curves at the 336 learning rates of the archived sweep `inputs/frozen/routes_to_chaos/fig3b_corrected.npz`. Returns use P = G² for iteration counts in the long protocol and estimates are per G. The long curve is also drawn in the middle panel of Figure 3 (`fig03_master_bifurcation`).

Run `python reproduce.py run figSM01_lyapunov_protocols`. The receipt records input hashes and verification results.

## Computation

Both curves use the 336 learning rates and start from `X = (0.3, 0.4, -0.3)`, `W = 0`. The long curve (`PAPER_LONG`) discards 1.6e7 iterates of `P`, warms up the QR frame for 10^4 iterates of `P` and measures the leading FTLE over 10^7 iterates of `P` in ten blocks of 10^6. The legend counts these as 3.2e7 discarded and 2e7 measured iterates of `G`. The short curve keeps 50,000 discarded and 20,000 measured iterates of `G`. Estimates are per iterate of `G`. The full run compares `protocols.npz` and `long_blocks.npz` bit for bit with the saved 10^7-iteration arrays.
