# Maintainer scripts

`generate_survey_blocks.py` writes `src/rmsprop_dynamics/kernels/survey_blocks.py`. It copies the three survey
kernels (`atlas_cell`, `euler_sample` and `survey_adam_cell_fused`) and adds statements that record the running log
sum at given measured iteration counts (every 10^6 iterations in the paper's surveys), plus the parallel batches
that run them over a grid. The added statements only read values, so the copied kernels give the same results bit
for bit. `tests/test_survey_blocks.py` checks that the generated file is current and that it agrees with the
kernels it copies.

```bash
.venv/bin/python maintainers/generate_survey_blocks.py
```

The printed values in `reference/printed_values/<script>.json` are the numbers printed in the paper and values of
the saved computations in `inputs/saved/`. Each value records its source, for example `Table SM7`. The saved inputs
are described in [`inputs/saved/PROVENANCE.md`](../inputs/saved/PROVENANCE.md).
