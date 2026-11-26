# Table SM7, C2 doublings, onset and census

Replays the local linear fits of the parent and daughter second Lyapunov estimates from the carried C2 sweeps, the onset of positive leading FTLEs and the 40-start census. The late events use the recorded fine-grid estimates.

Run `python reproduce.py run c2_doubling_route` for the manuscript settings. The receipt records input hashes and verification results.

## Saved runs

The runs of 2026-11-24 use the original starts, grids and jitter. The carried chains S1-S4 discard 3,000,000 P and S7 5,000,000 P; each rate then propagates the QR frame for 10,000 P and measures 10^7 P. The census discards 2,000,000 P, propagates 10,000 P and measures 10^7 P. Inputs in `inputs/frozen/routes_to_chaos/`: `c2_carried_chains_10m.npz` (h, rates per P, leading quarter-window rates, section counts of each chain), `c2_doublings_10m.json`, `c2_carried_receipt.json`, `c2_first_crossing_10m.json`, `c2_census_10m.npz` (h, labels, two leading full-window rates, leading quarter-window rates, classes) and `c2_census_10m.json`.
## Checks

- Protocol: 10^7 measured P, 10,000 P warm-up, discards of 3 or 5 million P; all rows valid.
- First doubling: the leading normal estimate of the stored C2 circles changes sign between `1.05168e-6` and `1.0517e-6`, and the interpolated zero rounds to `1.0516963`.
- The seven carried-chain fits are recomputed from the chain rates (same points and estimates as the saved record). Doublings 2 to 7 round to `1.0527781`, `1.0530245`, `1.0530781`, `1.0530896`, `1.0530921`, `1.0530926`; the spacing ratios to `4.39`, `4.59`, `4.68`, `4.59`, `5.00`; the S7 step to `5e-14`; and the last ratio, with each of the last three doublings moved by one step, ranges over `4` to `6.5`.
- Onset on S7: the full-window leading FTLE first exceeds `2e-5` per P at `1.05309285` (main text `1.053093`); at `1.0530928` it is `1.6e-5` per P and positive in each quarter; at `1.0530931` it is within `1e-5` per P of zero.
- Census: 40 starts at 101 rates in `[1.050, 1.056]`; classes recomputed from the saved rates equal the saved classes and the per-rate counts of the receipt; the first rate with runs above the cutoff is `1.05290` with 3 runs whose final-quarter leading FTLE is within `1e-5` per P of zero; the next is `1.05312` with 37 runs, each above the cutoff in every quarter; class totals (circle, torus, other, chaotic) are (1926, 271, 6, 1837).

## Evidence

REPRODUCIBLE_FLOATING_POINT rates; zeros, doublings, ratios, onset and census labels are NUMERICAL_DIAGNOSTIC.
