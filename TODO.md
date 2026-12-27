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
