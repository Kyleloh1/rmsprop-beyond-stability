# Maintainer scripts

`generate_survey_blocks.py` writes `src/rmsprop_dynamics/kernels/survey_blocks.py`. It copies the three survey
kernels (`atlas_cell`, `euler_sample` and `survey_adam_cell_clang`) and adds statements that record the running
log sum every 10^6 iterations, plus the parallel batches that run them over a grid. The added statements only read
values, so the copied kernels give the same results bit for bit. `tests/test_survey_blocks.py` checks that the
generated file is current and that it agrees with the original kernels.

```bash
.venv/bin/python maintainers/generate_survey_blocks.py
```

The reference values in each workflow's `reference_values.json` were taken from the authors' working files and
from the manuscript. Each value records its source, for example `manuscript main.tex, <place>`. The saved inputs
are described in [`inputs/frozen/PROVENANCE.md`](../inputs/frozen/PROVENANCE.md).
