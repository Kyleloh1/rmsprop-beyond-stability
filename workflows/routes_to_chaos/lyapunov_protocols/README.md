# Figure SM1, Lyapunov exponent protocols

Redraws the short- and long-window finite-time exponent curves from the archived 336-lane sweep. Returns use P = G² for iteration counts in the long protocol and estimates are per G. The archived sweep is also used for the middle panel of Figure 3.

Run `python reproduce.py run lyapunov_protocols` for the manuscript settings. The receipt records input hashes and verification results.

## Manuscript protocol (`reproduce.py run`)

Both curves use the 336 learning rates and start from `X = (0.3, 0.4, -0.3)`, `W = 0`. The long curve (`PAPER_LONG`) discards 1.6e7 iterates of `P`, warms up the QR frame for 10^4 iterates of `P` and measures the leading FTLE over 10^7 iterates of `P` in ten blocks of 10^6. The legend counts these as 3.2e7 discarded and 2e7 measured iterates of `G`. The short curve keeps 50,000 discarded and 20,000 measured iterates of `G`. Estimates are per iterate of `G`. The full manuscript run compares `protocols.npz` and `long_blocks.npz` bit for bit with the saved 10^7-iteration arrays. Outside paper mode, the workflow redraws the archived 336-lane arrays of `inputs/frozen/routes_to_chaos/fig3b_corrected.npz`.
