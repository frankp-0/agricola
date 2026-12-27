# To Do

- Add practical tips to docs

## Memory

- Level 0: read dosages as int8 (pgenlib `read_list`) instead of int32 alleles.
- Level 1: load each phenotype's predictions into one preallocated array and split the
  folds once.
- Level 0: write predictions to memory-mapped .npy files instead of holding them in RAM.
- Step 2: measure block memory at biobank scale ((N, B, K, P) arrays in `_prep_block`).

## Parallelism

- Document splitting jobs by chromosome (`--chrom`).
- Split the `--p-het-threshold` second pass across devices.
- Read the next block on a background thread: revisit on GPU (reading is ~4-8% on CPU).
- Step 1: split level 0 by samples with `shard_map` (not by blocks, which multiplies
  memory), only if step 1 becomes the bottleneck.
