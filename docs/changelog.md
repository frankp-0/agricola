# CHANGELOG

Notable changes to agricola (starting with v1.0.0) will be documented here.

## [v1.10.0] - 2027-01-01

[v1.10.0]: https://github.com/frankp-0/agricola/compare/v1.9.0...v1.10.0

### Added

- `cis` (experimental): cis-eQTL mapping with step 2's local-ancestry-aware tests, from
  expression in tensorQTL's BED layout. It writes every gene-variant pair and each
  gene's lead variant. `--permutations` adds gene-level p-values (beta approximation)
  and q-values for eGenes, overall and per ancestry; `--independent` finds each eGene's
  independent signals by stepwise conditioning. See the
  [eQTL Mapping](cli/eqtl.md) guide.
- `--condition-list` for `step2`, `all-steps` and `cis`: condition the tests on the
  listed variants' dosages, as in regenie. A conditioning variant's own homogeneous
  test is then empty.

### Fixed

- Step 2's automatic block size now scales with the number of ancestries. v1.9.0
  underestimated the memory needed with more than two ancestries.

## [v1.9.0] - 2026-12-27

[v1.9.0]: https://github.com/frankp-0/agricola/compare/v1.8.0...v1.9.0

### Changed

- Step 2 chooses its block size from the memory available: `--block-size` (`step2`) and
  `--block-size2` (`all-steps`) now default to the largest block that fits in half the
  memory limit (a job scheduler or container limit, the machine's RAM, or GPU memory),
  up to 1000 variants, and the chosen size is logged. A block needs about
  200 bytes x samples x variants x phenotypes, so the old defaults (1000 and 500)
  needed hundreds of GB for large cohorts. Smaller blocks are not slower while each
  device has enough work. Setting `--block-size` still overrides it. Results can differ
  from v1.8.0 at the rounding level.

## [v1.8.0] - 2026-12-27

[v1.8.0]: https://github.com/frankp-0/agricola/compare/v1.7.6...v1.8.0

### Added

- `--devices` for `step2` and `all-steps`: each step 2 block's variants are split across
  devices (CPU cores or GPUs). The default uses all of them; on CPU, one device per core
  the job may use (on Linux this respects a Slurm allocation). Step 2 ran about twice as
  fast on an 8-core laptop. Results match a one-device run up to rounding, so they differ
  slightly from earlier versions. Each device holds its own copy of the phenotypes and
  covariates; use `--devices` to limit memory on large machines.

### Changed

- Step 1 is faster: level 0 and quantitative-trait level 1 compute XᵀX once per
  cross-validation fold, as regenie does. Level 0 blocks run 3-6x faster; results are
  unchanged up to rounding.
- Step 1 uses less memory: genotypes are read as int8 dosages, level 0 predictions are
  written to disk as they are computed, and level 1 makes fewer copies of them.
- `--memory-mode` now affects only binary-trait level 1.
- Python API: `step1` cross-validation masks must describe K-fold folds (at least two
  folds, each sample held out in exactly one, and `train_mask` the complement of
  `test_mask`). The CLI always produced such masks.
- Requires lanctools 2.0.0, which reads genotypes as int8 (less memory in step 2).
- The docs recommend `--p-het-threshold 5e-8` for large binary-trait score-test runs.

### Fixed

- Missing genotype calls were used as genotype values (-9). They are now mean-imputed,
  as in regenie: step 1 uses the variant's mean dosage, and step 2 the allele frequency
  of each haplotype's local ancestry.

## [v1.7.6] - 2026-12-23

[v1.7.6]: https://github.com/frankp-0/agricola/compare/v1.7.5...v1.7.6

### Fixed

- Step 1 level 1 for binary traits now scales the ridge penalties by 3/pi^2, as regenie
  does: for logistic ridge the penalty is the inverse prior variance of the effects on the
  logit scale, where the residual variance is pi^2/3. Binary-trait step 1 predictions
  change.

## [v1.7.5] - 2026-12-23

[v1.7.5]: https://github.com/frankp-0/agricola/compare/v1.7.4...v1.7.5

### Fixed

- A fresh install failed in `step2` and `all-steps` with "No module named 'scipy'":
  scipy was only installed through jax, and jax 0.12 no longer depends on it. scipy is
  now a declared dependency.

### Changed

- `agricola --help` shows a one-line description of each command.
- Internal cleanup: consistent docstrings, input validation organized by step, and a
  smaller, documented test suite. Results are unchanged.

## [v1.7.4] - 2026-12-22

[v1.7.4]: https://github.com/frankp-0/agricola/compare/v1.7.3...v1.7.4

### Fixed

- With `--overwrite` (the default for the Python `step2` function), an invalid step 2
  call, for example `--impute` with binary traits, deleted the existing output directory
  before reporting the error. Inputs are now validated before the directory is replaced.
- The row order of step 2 output files differed between runs of the same command. Rows
  are now written in a reproducible order; values are unchanged.
- `--help` examples used option names that do not exist (`--plink-prefix`,
  `--lanc-file`), and the CLI options reference listed nonexistent `all-steps` options
  (`--block-size0`), wrong block size defaults and was missing several options.

### Changed

- `--outdir` is now a required option for `step2` and `all-steps`. Omitting it used to
  fail later with an unclear error.
- Internal code reorganization (step 1 and step 2 are now packages of focused modules)
  and type checking with pyright in CI. Results are unchanged.

## [v1.7.3] - 2026-12-22

[v1.7.3]: https://github.com/frankp-0/agricola/compare/v1.7.2...v1.7.3

### Fixed

- Rank-deficiency checks used tolerances that grow with the number of samples, which in
  single precision (the default) discarded real information at biobank scale: valid
  covariates could be rejected as collinear from about 1M samples, and rare-ancestry
  columns or genotypes strongly correlated with local ancestry could be dropped from
  tests. All checks now use one rule that does not depend on sample size.
- The heterogeneous-versus-homogeneous score statistic could be wrong when the
  het-vs-hom design was rank deficient, for example when one ancestry-specific genotype
  column was fully explained by local ancestry.

### Changed

- The binary score test is faster with a `--p-het-threshold` between 0 and 1: the
  selected variants no longer trigger a new compilation for each distinct number of
  selected variants. The documentation now explains which threshold values are intended.

## [v1.7.2] - 2026-12-21

[v1.7.2]: https://github.com/frankp-0/agricola/compare/v1.7.1...v1.7.2

### Fixed

- Step 2 could fail while writing results for binary traits with the score test,
  `--no-adjust-lanc` and a `--p-het-threshold` between 0 and 1. `CONVERGED` is now
  always a boolean column for binary traits and is documented in the output schema.

## [v1.7.1] - 2026-12-21

[v1.7.1]: https://github.com/frankp-0/agricola/compare/v1.7.0...v1.7.1

### Fixed

- Step 1 level 1 for binary traits treated missing phenotypes as mean-imputed
  (fractional) outcomes in the covariate model, the logistic ridge fits and the
  cross-validation criterion. Samples with a missing phenotype are now excluded
  from these fits, as in regenie. Re-running step 1 is recommended for binary
  traits with missing phenotypes.
- Documentation for `--partition-phenotypes`, `--verbose`, the
  `LOG10P_HET_VS_HOM` column, and the `step2` Python API arguments

## [v1.7.0] - 2026-12-21

[v1.7.0]: https://github.com/frankp-0/agricola/compare/v1.6.0...v1.7.0

### Added

- Step 2 writes an empty `_SUCCESS` file to the output directory on completion;
  a failed run no longer flushes buffered results

### Fixed

- `--samples-file` filtering was quadratic in the number of samples
- Clear errors for duplicate IIDs in psam/phenotype/covariate files, mismatched
  numbers of plink and lanc files, and genotype sample counts that do not match
  the phenotypes

## [v1.6.0] - 2026-12-21

[v1.6.0]: https://github.com/frankp-0/agricola/compare/v1.5.0...v1.6.0

### Added

- `--debug-dump-path` option for `agricola step2` on the command line

### Fixed

- `LOG10P_CCT` was `-inf` when P_HET or P_HOM fell below ~1e-16
- Binary-trait level 1 cross-validation omitted the covariate offset from the
  log-likelihood, which could select a suboptimal penalty. Re-running step 1 is
  recommended for binary traits.

## [v1.5.0] - 2026-09-24

[v1.5.0]: https://github.com/frankp-0/agricola/compare/v1.4.0...v1.5.0

### Added

- Debug option to dump block input in step 2

### Fixed

- Report pipeline progress in non-interactive jobs

## [v1.4.0] - 2026-09-12

[v1.4.0]: https://github.com/frankp-0/agricola/compare/v1.3.5...v1.4.0

### Added

- Milestone progress logging for batch jobs

## [v1.3.5] - 2026-09-12

[v1.3.5]: https://github.com/frankp-0/agricola/compare/v1.3.4...v1.3.5

### Fixed

- Bug where phenotype column has NULL type in step 2

## [v1.3.4] - 2026-09-11

[v1.3.4]: https://github.com/frankp-0/agricola/compare/v1.3.3...v1.3.4

### Fixed

- Omit reference columns for categorical covariates

## [v1.3.3] - 2026-09-11

[v1.3.3]: https://github.com/frankp-0/agricola/compare/v1.3.2...v1.3.3

### Fixed

- Align NumPy datatypes with JAX

## [v1.3.2] - 2026-09-10

[v1.3.2]: https://github.com/frankp-0/agricola/compare/v1.3.1...v1.3.2

### Fixed

- Bug in _bt_score_lanc computing chisq test before mask is applied

## [v1.3.1] - 2026-09-10

[v1.3.1]: https://github.com/frankp-0/agricola/compare/v1.3.0...v1.3.1

### Fixed

- Use minor instead of coded allele for allele count thresholds

## [v1.3.0] - 2026-09-10

[v1.3.0]: https://github.com/frankp-0/agricola/compare/v1.2.0...v1.3.0

### Added

- Option to specify allele count threshold for genotype (min-ac-h) and ancestry-deconvoluted genotype (min-ac-g)

## [v1.2.0] - 2026-09-09

[v1.2.0]: https://github.com/frankp-0/agricola/compare/v1.1.0...v1.2.0

### Added

- Score test for heterogeneous vs. homogeneous model
- p-het-threshold option to test het vs. hom model only for variants/phenotypes passing P_HET < threshold
- Warm start for _bt_lanc_score

### Fixed

- Remove 1-step approximation from v1.1.0

## [v1.1.0] - 2026-09-08

[v1.1.0]: https://github.com/frankp-0/agricola/compare/v1.0.0...v1.1.0

### Added

- Increased tolerance for binary trait tests
- Use 1-step approximation for the null Y ~ offset + L model in _bt_lanc_score

## [v1.0.0] - 2026-09-06

- First release version
