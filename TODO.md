# To Do

- Add practical tips to docs

## Memory

- Step 2: store each block's genotypes once instead of once per phenotype (center them
  inside the kernel), cutting the (N, B, K, P) inputs P-fold.

## Parallelism

- Document splitting jobs by chromosome (`--chrom`).
- Read the next block on a background thread: revisit on GPU (reading is ~4-8% on CPU).
- Step 1: split level 0 by samples with `shard_map` (not by blocks, which multiplies
  memory), only if step 1 becomes the bottleneck.

## Binary traits

- Measure calibration of the binary tests under case-control imbalance (prevalence
  1-5%) and low allele counts, per test (het, hom, per-ancestry, CCT; score and Wald).
- If inflated: approximate Firth regression as in regenie (covariates in the null
  offset, Firth-penalized variant fits), as a second pass for variants below a nominal
  p threshold, reusing the binary het-vs-hom second pass. Penalized LRTs cover the
  multi-df tests and fix separation in ancestry-specific columns. A saddlepoint
  approximation only applies to the 1-df score tests (hom, per-ancestry), not het or
  het-vs-hom.
