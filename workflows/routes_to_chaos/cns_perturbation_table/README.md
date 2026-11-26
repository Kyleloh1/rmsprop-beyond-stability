# Table SM8, distances from the 32-fold circle

Replays the printed summaries from the 131,072-node reprojection of the selected starts and the separate normal Lyapunov checks. All iteration counts and normal rates refer to P = G².

Run `python reproduce.py run cns_perturbation_table` for the manuscript settings. The receipt records input hashes and verification results.

## Saved runs

The leading normal estimates are the q = 32 trials of `inputs/frozen/routes_to_chaos/cns_brackets_10m.json`, measured over 10^7 P after 100,000 are discarded, as the Table SM8 caption states. Both trials at each h round to `-6.95e-4` and `+4.98e-4`.
The distances of the 16 selected starts always come from `inputs/frozen/routes_to_chaos/A_sym_CNS_x32_local_visibility_multiphase.npz`: at most `5.45e-9` at `h = 1.001845e-6` and `3.0e-6` to `4.7e-5` at `1.0018475e-6` after 16,384 P.

## Evidence

REPRODUCIBLE_FLOATING_POINT estimates and distances; the stability reading is a NUMERICAL_DIAGNOSTIC.
