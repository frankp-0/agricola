# To Do

- Add practical tips to docs

## Step 1

- Fold sums: compute XᵀX once per fold and sum the training folds (level 0 and quantitative
  level 1), as in regenie.
  - Step 1 functions take one fold assignment instead of train and test masks.
  - Predict each sample once, with the model from the fold that held it out (also in
    `_cv_chromosome_contributions`).
  - Drop `ridge_lowmem` and `ridge_lowmem_folds`; `--memory-mode` then only affects
    binary level 1.
  - Regenerate the stored step 1 outputs with real folds (the test inputs use all-ones masks).
  - Profile a full step 1 before and after.

## Parallelism

- Split each step 2 block's variants across all CPU cores or GPUs, with a `--devices`
  option.
- Read the next block on a background thread while the kernel runs.
- Document splitting jobs by chromosome (`--chrom`).
- Step 1: split level 0 blocks across devices (after fold sums).
