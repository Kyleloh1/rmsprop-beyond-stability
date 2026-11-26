# Tables SM4 and SM5, normal Lyapunov exponent checks

Reports the interpolation and QR windows and derives the ranges of leading weighted and ordinary estimates from the regenerated common-parameter trials, per P = G². The C0 range includes the first two QR estimates, and torus ranges use the first. Endpoints are rounded outward at the printed precision.

Run `python reproduce.py run normal_lyapunov_table` for the manuscript settings. The receipt records input hashes and verification results.

## Manuscript protocol (`reproduce.py run`)

The upstream trials of `circles_h1p0514` and `tori_h1p0514` discard 100,000 iterates of `P` and measure 10^6 and 10^7 iterates of `P`, on the interpolation grids 16,384 (circles) and 2048 x 256 (tori) of Table SM4. The circles start at phases 0 and 0.713 and each torus at one pair of phases. The printed range endpoints of Table SM5 are rounded to nearest, so the paper version compares them with round-half-even rounding (`reference_values.json`, `paper`). Other versions keep the outward rounding of the earlier tables and the v1 horizons of the upstream workflows.
