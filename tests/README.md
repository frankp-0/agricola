# agricola tests

Run everything from the repository root (tests use relative paths under `tests/data`):

```bash
uv run pytest                              # full suite with coverage
uv run pytest --no-cov -q tests/test_step2.py   # one file
```

The first run compiles JAX kernels and takes about a minute; later runs reuse
`.jax_cache/` (see `conftest.py`) and take about 20 seconds.

## Three kinds of test

1. **Stored outputs.** Run the code on fixed toy inputs and compare with saved results.
   They catch *any* change in results, but cannot tell whether the saved numbers were
   right in the first place.
2. **Independent references.** Compare a result with something computed another way: a
   direct formula, a float64 reference, numpy's `matrix_rank`, or a complete-case refit.
   These catch bugs, including ones that were always there.
3. **Behavior checks.** A specific behavior that matters to users, usually one that once
   broke: inputs are validated, earlier results survive an invalid call, output rows keep
   their order. The test name says what is checked.

## What each file covers

| File | What it protects |
| --- | --- |
| `test_step2_golden.py` | **All step 2 numbers** (stored outputs): 36 configurations covering trait type, test type, local-ancestry adjustment, missing phenotypes and the het-vs-hom threshold. Runs in float64 so results agree across platforms. |
| `test_step1.py` | **All step 1 numbers** (stored outputs for level 0 and level 1); fold-sum ridge predictions against direct fits on each fold's training samples; mean imputation of missing genotype calls; the binary cross-validation criterion and missing binary phenotypes against independent references; the cross-validation masks; a table of invalid inputs per level. |
| `test_statistics.py` | The step 2 kernels: stored outputs on deliberately rank-deficient designs; the het-vs-hom and joint score statistics against float64 references; masking of filtered columns and missing samples in every kernel. |
| `test_numerical.py` | The rank rules that decide when a column is collinear or constant, including the biobank-scale cases (N = 2M in float32) that tolerances growing with N used to get wrong. |
| `test_step2.py` | Step 2 behaviors: a table of invalid inputs; results that do not depend on the block size or the number of devices; the automatic block size and the job memory limit it reads; ancestry-specific imputation of missing alleles; allele-count filters; which variants get the binary het-vs-hom pass; a variant explained by the covariates (conditioned on) gets no hom test in any kernel; empty blocks; earlier results survive an invalid call and are replaced by a valid one with `overwrite`; the Cauchy combination test against its formula; the Parquet writer (success marker, nothing written on error, row order). |
| `test_cis.py` | cis-eQTL mapping: results equal step 2's within each gene's window (score and Wald, float64); each gene's lead variant is its smallest CCT p-value and each ancestry's lead its smallest per-ancestry p-value, and genes with no variants in their window are listed; each permutation's minimum of the CCT and of each ancestry's test (permutation kernels) equals cis mapping on that permuted expression (step 2 kernels), for score and Wald with and without local ancestry and with padded chunks; the float32 permutation CCT and closed-form chi-square tails; the beta p-value's small-p asymptote and the Storey q-values (with the Benjamini-Hochberg fallback); independent signals (forward-backward selection on scripted scans, and a rescan equals cis with the conditioning variant as a covariate); a table of invalid inputs. |
| `test_cli.py` | The command line end to end (step1, step2, all-steps, cis, including aligning the expression file's samples with the .psam, and `--condition-list` dosages added to the covariates) and input-file loading (sample order, categorical covariates, duplicate IIDs, mismatched file counts). |

Shared fixtures live in `conftest.py`: `toy_pgen_datasets` and `toy_lanc_datasets`, the
toy chromosomes 20-22 (20 samples) in `tests/data`. `conftest.py` also gives JAX three CPU
devices, so every step 2 test splits its blocks across devices.

## Stored files

| Files | Used by | How to regenerate |
| --- | --- | --- |
| `tests/data/step2_golden/*.parquet` | `test_step2_golden.py` | `uv run python tests/test_step2_golden.py` |
| `tests/data/level0/*.npy`, `tests/data/level1/*.npz` | `test_step1.py` | Run the stored-output tests' inputs through the current code and save the results |
| `tests/data/stats_results/*.npz` | `test_statistics.py` | Same: save the kernel outputs (`np.savez`, one array per `KernelResult` field) |
| `tests/data/step1_pred.pkl` | `test_cli.py` | Step 1 predictions read by the `step2` CLI test (`--step1-prefix tests/data/step1_pred`) |

Regenerate stored files only for a deliberate change in results, check the new numbers
against an independent reference first, and say so in the commit message. The other
files in `tests/data` (`chr*`, `pheno.tsv`, `covar.tsv`, ...) are the toy dataset, also
used by the CLI examples in the docs.

## Adding or removing a test

Keep a test only if both answers are yes:

1. **Does the behavior matter?** Wrong numbers, wrong sample alignment or lost data
   matter; log formatting and internal array shapes usually do not.
2. **Is it not already protected?** Every step 2 kernel path already runs in the golden
   tests, so a new test should check something they cannot: an independent reference,
   an edge case, or a specific behavior.

For a numerical fix, add a test against an independent reference, not only a stored
output.
