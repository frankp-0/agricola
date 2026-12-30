# CLI Options

## Global Options

These options are shared by the commands where applicable.

| Option | Argument | Type | Description |
| --- | --- | --- | --- |
| `--plink` | TEXT | optional | Plink2 file prefix. This option can be repeated to specify multiple files. Provide this or `--plink-list`, not both |
| `--plink-list` | TEXT | optional | File containing plink2 prefixes, one per line. Provide this or `--plink`, not both |
| `--ancestries` | TEXT | optional | Ancestry names for step 2 and all-steps, comma-separated and ordered as in .lanc files |
| `--pheno-file` | TEXT | required | Phenotype file |
| `--pheno` | TEXT | optional | Phenotype to include in the analysis. This option can be repeated to specify multiple phenotypes or omitted to use all phenotypes |
| `--pheno-list` | TEXT | optional | File containing phenotypes to include in the analysis, one per line. This option can be omitted to use all phenotypes |
| `--covar-file` | TEXT | optional | Covariates file |
| `--covar` | TEXT | optional | Covariate to include in the analysis. This option can be repeated to specify multiple covariates or omitted to use all covariates |
| `--covar-list` | TEXT | optional | File containing covariates to include in the analysis, one per line. This option can be omitted to use all covariates |
| `--catcovar` | TEXT | optional | Categorical covariate to include in the analysis. This option can be repeated to specify multiple categorical covariates |
| `--catcovar-list` | TEXT | optional | File containing categorical covariates to include in the analysis, one per line |
| `--samples-file` | TEXT | optional | Samples file |
| `--trait-type` | TEXT | optional | Trait type: quantitative (qt) or binary (bt) [default: qt] |
| `--double-precision` | | optional | Whether to use double instead of single precision [default: `--no-double-precision`] |
| `--backend` | TEXT | optional | JAX backend to use, e.g. `cpu` or `cuda`. JAX detects the backend automatically; set this to override it, e.g. to use the CPU when a GPU is available |
| `--log` | TEXT | optional | Log file |
| `--verbose` | | optional | Whether to log debugging info [default: `--no-verbose`] |

!!! info

    `--plink` can be repeated to specify multiple files.
    E.g., `--plink tests/data/chr20 --plink tests/data/chr21 --plink tests/data/chr22`

!!! warning

    Either `--plink` or `--plink-list` must be provided, but not both. For `--pheno` and
    `--pheno-list` and `--covar` and `--covar-list`, either one may be provided
    or neither (to use all phenotypes/covariates).

!!! warning

    Categorical covariates specified through `catcovar` or `catcovar-list` must
    be a subset of the full list provided through `covar` or `covar-list`

## Step 1 Options

These are the non-global options for `step1`:

| Option | Argument | Type | Description |
| --- | --- | --- | --- |
| `--output` | TEXT | required | Step 1 predictions will be serialized and written to prefix.pkl |
| `--level0-dir` | TEXT | optional | Directory to save level 0 predictions to (a temporary folder if omitted) |
| `--variant-file` | TEXT | optional | File with variants to include, one per line |
| `--condition-list` | TEXT | optional | File with variant IDs to condition on, one per line: their dosages are added to the covariates of the association tests (see Step 2 Options) |
| `--h2-prior` | TEXT | optional | SNP heritability priors, comma-separated [default: 0.01,0.255,0.5,0.745,0.99] |
| `--block-size` | INTEGER | optional | Number of variants per block [default: 1000] |
| `--seed` | INTEGER | optional | Random seed [default: 100] |
| `--loocv` | | optional | Use leave-one-out cross-validation (only for rare binary traits) [default: no-loocv] |
| `--prune-blocks` | | optional | Whether to sample variants in level 0 so that the number of variants is a multiple of the block size, which speeds up JIT compilation [default: `--prune-blocks`] |
| `--memory-mode` | TEXT | optional | Memory strategy for binary-trait level 1 in step 1: `standard` (all penalties and folds at once), `low` (one penalty at a time), or `lowest` (one penalty and fold at a time). Quantitative traits always use the fast fold-sum ridge [default: `standard`] |

## Step 2 Options

These are the non-global options for `step2`:

| Option | Argument | Type | Description |
| --- | --- | --- | --- |
| `--lanc` | TEXT | optional | Local ancestry .lanc file for step 2 and all-steps. This option can be repeated to specify multiple files |
| `--lanc-list` | TEXT | optional | File containing .lanc file paths for step 2 and all-steps, one per line |
| `--outdir` | TEXT | required | Output directory. With `--no-overwrite`, it must not already exist |
| `--overwrite` | | optional | If true, any existing folders and files in `--outdir` are deleted. If false, `--outdir` must not already exist [default: `--no-overwrite`] |
| `--step1-prefix` | TEXT | optional | Read step 1 predictions from `{prefix}.pkl`. If not provided, agricola does not condition on whole-genome predictions |
| `--variant-file` | TEXT | optional | File with variants to include, one per line |
| `--condition-list` | TEXT | optional | File with variant IDs to condition on, one per line: their dosages are added to the covariates of the association tests (see Step 2 Options) |
| `--chrom` | TEXT | optional | Specify a single chromosome for step 2 |
| `--test-type` | TEXT | optional | Either "score" or "wald" [default: score] |
| `--adjust-lanc` | | optional | Either `--adjust-lanc` or `--no-adjust-lanc` [default: `--adjust-lanc`] |
| `--p-het-threshold` | FLOAT | optional | Report the heterogeneous-versus-homogeneous test only when `P_HET` is at most this value. [default: `1.0`] |
| `--impute` | | optional | Either `--impute` or `--no-impute`. This must be `--no-impute` for binary traits. [default: `--no-impute`] |
| `--block-size` | INTEGER | optional | Number of variants per block. Most users should leave this unset (see below) [default: the largest that fits in memory, up to 1000] |
| `--min-ac` | INTEGER | optional | Legacy minimum allele count for both G (ancestry-deconvoluted genotype) and H (genotype) [default: 50] |
| `--min-ac-g` | INTEGER | optional | Minimum allele count for ancestry-deconvoluted genotypes |
| `--min-ac-h` | INTEGER | optional | Minimum allele count for the total genotype |
| `--partition-phenotypes` | | optional | Whether to write output Parquet files into one folder per phenotype, e.g. `outdir/trait0/part-0_000000.parquet`. With many phenotypes this can produce very small files unless `--max-rows` is increased [default: `--partition-phenotypes`] |
| `--max-rows` | INTEGER | optional | Maximum number of rows per phenotype to keep in memory before writing an output file. Defaults to 5000000 / number of phenotypes |
| `--debug-dump-path` | TEXT | optional | Developer option: write the selected statistics kernel inputs for the first variant block to this `.npz` file |
| `--devices` | INTEGER | optional | Number of devices (CPU cores or GPUs) to split step 2 across. On Linux, the default counts only the CPU cores the job may use (e.g. a job scheduler or container allocation) [default: all available] |

!!! info

    `--no-impute` must be used for binary traits. If any quantitative traits have
    missing values, computational performance can be (often greatly) improved
    by using `--impute`, which mean-imputes all missing phenotype values.

!!! info

    `--debug-dump-path` writes the exact selected statistics-kernel inputs for
    the first variant block to an `.npz` file. It is intended for troubleshooting
    and is not needed for routine analyses.

!!! info

    `--plink` and `--lanc` can be repeated to specify multiple files.
    E.g., `--plink tests/data/chr20 --plink tests/data/chr21 --plink tests/data/chr22`

!!! info

    Set `p-het-threshold=0` to never report the heterogeneity-versus-homogeneity
    test, or `p-het-threshold=1.0` to always perform it. Values in between are
    meant for strict thresholds such as genome-wide significance (e.g. `5e-8`),
    which reports the test only at associated loci, where it is meaningful.

    Only the binary score test runs faster with a threshold: each selected variant
    needs an extra logistic regression fit, so `5e-8` is recommended for large
    binary-trait runs. Other tests compute het-vs-hom for every variant and the
    threshold only hides the results.

    The reported het-vs-hom p-values are conditional on passing the `P_HET`
    threshold.

!!! info

    Step 2 needs about 65 bytes × samples × variants per block × phenotypes ×
    ancestries of memory for each block. By default the block size is the largest
    that fits in half of the memory limit (a job scheduler or container limit if
    there is one, otherwise the machine's RAM, or the GPU memory), up to 1000
    variants; the chosen size is logged. Smaller blocks are not slower as long as
    each device has enough work, so this keeps large cohorts within memory without
    costing speed.

!!! info

    `--condition-list` conditions the tests on the listed variants, as regenie's option
    of the same name does: each variant's dosage (missing calls replaced by the mean)
    becomes a covariate of step 2 or cis, not of step 1. The variants may be on any of
    the input files. A conditioning variant's own homogeneous test is then empty, but its
    heterogeneous test remains: conditioning on the dosage removes a shared effect, not
    differences between ancestries.

!!! warning

    Plink2 and .lanc files must match, meaning you must
    provide the same number of plink2/.lanc files in the same order.

!!! warning

    Either `--plink` or `--plink-list` must be provided, but not both.
    The same applies to `--lanc` and `--lanc-list`. For `--pheno` and
    `--pheno-list` and `--covar` and `--covar-list`, either one may be provided
    or neither (to use all phenotypes/covariates).

## cis Options

These are the non-global options for `cis` (cis-eQTL mapping). Expression has one
column per sample and no missing values, so all genes share each variant's design.

| Option | Argument | Type | Description |
| --- | --- | --- | --- |
| `--lanc` | TEXT | optional | Local ancestry .lanc file. This option can be repeated to specify multiple files |
| `--lanc-list` | TEXT | optional | File containing .lanc file paths, one per line |
| `--expression` | TEXT | required | Gene expression BED file (see [File Formats](formats.md#gene-expression)) |
| `--outdir` | TEXT | required | Output directory. With `--no-overwrite`, it must not already exist |
| `--overwrite` | | optional | If true, an existing `--outdir` is deleted first [default: `--no-overwrite`] |
| `--covar-file` | TEXT | optional | Covariates file, e.g. genetic and expression principal components |
| `--covar`, `--covar-list` | TEXT | optional | Covariates to include, as for `step2` [default: all] |
| `--catcovar`, `--catcovar-list` | TEXT | optional | Categorical covariates, as for `step2` |
| `--samples-file` | TEXT | optional | Samples file |
| `--variant-file` | TEXT | optional | File with variants to include, one per line |
| `--condition-list` | TEXT | optional | File with variant IDs to condition on, one per line: their dosages are added to the covariates of the association tests (see Step 2 Options) |
| `--chrom` | TEXT | optional | Test only this chromosome |
| `--cis-window` | INTEGER | optional | Test variants within this many base pairs of each gene's TSS [default: 1000000] |
| `--permutations` | INTEGER | optional | Permutations for gene-level p-values, e.g. 1000; 0 for nominal results only [default: 0] |
| `--seed` | INTEGER | optional | Random seed for the permutations [default: 100] |
| `--independent` | | optional | Also find each eGene's independent signals by stepwise conditioning, as in tensorQTL (see [File Formats](formats.md#independent-signals)). Requires `--permutations` [default: `--no-independent`] |
| `--fdr` | FLOAT | optional | False discovery rate defining eGenes for `--independent` [default: 0.05] |
| `--block-size` | INTEGER | optional | Number of variants per block [default: the largest that fits in memory, up to 1000] |
| `--min-ac`, `--min-ac-g`, `--min-ac-h` | INTEGER | optional | Minimum allele counts, as for `step2` [default: 50] |
| `--test-type` | TEXT | optional | Either "score" or "wald" [default: score] |
| `--adjust-lanc` | | optional | Either `--adjust-lanc` or `--no-adjust-lanc` [default: `--adjust-lanc`] |
| `--devices` | INTEGER | optional | Number of devices (CPU cores or GPUs) to split blocks across [default: all available] |

Samples are those in the genotype files (and `--samples-file`) that also have an
expression column and complete covariates, in `.psam` order.

## All Steps Options

These are the non-global options for `all-steps`

| Option | Argument | Type | Description |
| --- | --- | --- | --- |
| `--lanc` | TEXT | optional | Local ancestry .lanc file for step 2 and all-steps. This option can be repeated to specify multiple files |
| `--lanc-list` | TEXT | optional | File containing .lanc file paths for step 2 and all-steps, one per line |
| `--outdir` | TEXT | required | Output directory. With `--no-overwrite`, it must not already exist |
| `--overwrite` | | optional | If true, any existing folders and files in `--outdir` are deleted. If false, `--outdir` must not already exist [default: `--no-overwrite`] |
| `--variant-file1` | TEXT | optional | File with variants to include for step 0/1, one per line |
| `--variant-file2` | TEXT | optional | File with variants to include for step 2, one per line |
| `--condition-list` | TEXT | optional | File with variant IDs to condition on, one per line: their dosages are added to the covariates of the association tests (see Step 2 Options) |
| `--level0-dir` | TEXT | optional | Directory to save level 0 predictions to (a temporary folder if omitted) |
| `--chrom` | TEXT | optional | Specify a single chromosome for step 2 |
| `--h2-prior` | TEXT | optional | SNP heritability priors, comma-separated [default: 0.01,0.255,0.5,0.745,0.99] |
| `--test-type` | TEXT | optional | Either "score" or "wald" [default: score] |
| `--adjust-lanc` | | optional | Either `--adjust-lanc` or `--no-adjust-lanc` [default: `--adjust-lanc`] |
| `--p-het-threshold` | FLOAT | optional | Report the heterogeneous-versus-homogeneous test only when `P_HET` is at most this value. [default: `1.0`] |
| `--impute` | | optional | Either `--impute` or `--no-impute`. This must be `--no-impute` for binary traits. [default: `--no-impute`] |
| `--block-size1` | INTEGER | optional | Number of variants per block in step 1 [default: 1000] |
| `--block-size2` | INTEGER | optional | Number of variants per block in step 2. Most users should leave this unset (see the `step2` notes) [default: the largest that fits in memory, up to 1000] |
| `--min-ac` | INTEGER | optional | Legacy minimum allele count for both G (ancestry-deconvoluted genotype) and H (genotype) [default: 50] |
| `--min-ac-g` | INTEGER | optional | Minimum allele count for ancestry-deconvoluted genotypes |
| `--min-ac-h` | INTEGER | optional | Minimum allele count for the total genotype |
| `--seed` | INTEGER | optional | Random seed [default: 100] |
| `--loocv` | | optional | Use leave-one-out cross-validation (only for rare binary traits) [default: no-loocv] |
| `--prune-blocks` | | optional | Whether to sample variants in level 0 so that the number of variants is a multiple of the block size, which speeds up JIT compilation [default: `--prune-blocks`] |
| `--memory-mode` | TEXT | optional | Memory strategy for binary-trait level 1 in step 1: `standard` (all penalties and folds at once), `low` (one penalty at a time), or `lowest` (one penalty and fold at a time). Quantitative traits always use the fast fold-sum ridge [default: `standard`] |
| `--partition-phenotypes` | | optional | Whether to write output Parquet files into one folder per phenotype, e.g. `outdir/trait0/part-0_000000.parquet`. With many phenotypes this can produce very small files unless `--max-rows` is increased [default: `--partition-phenotypes`] |
| `--max-rows` | INTEGER | optional | Maximum number of rows per phenotype to keep in memory before writing an output file. Defaults to 5000000 / number of phenotypes |
| `--devices` | INTEGER | optional | Number of devices (CPU cores or GPUs) to split step 2 across. On Linux, the default counts only the CPU cores the job may use (e.g. a job scheduler or container allocation) [default: all available] |

!!! info

    `--no-impute` must be used for binary traits. If any quantitative traits have
    missing values, computational performance can be (often greatly) improved
    by using `--impute`, which mean-imputes all missing phenotype values.

!!! info

    `--plink` and `--lanc` can be repeated to specify multiple files.
    E.g., `--plink tests/data/chr20 --plink tests/data/chr21 --plink tests/data/chr22`

!!! info

    Set `p-het-threshold=0` to never report the heterogeneity-versus-homogeneity
    test, or `p-het-threshold=1.0` to always perform it. Values in between are
    meant for strict thresholds such as genome-wide significance (e.g. `5e-8`),
    which reports the test only at associated loci, where it is meaningful.

    Only the binary score test runs faster with a threshold: each selected variant
    needs an extra logistic regression fit, so `5e-8` is recommended for large
    binary-trait runs. Other tests compute het-vs-hom for every variant and the
    threshold only hides the results.

    The reported het-vs-hom p-values are conditional on passing the `P_HET`
    threshold.

!!! warning

    Plink2 and .lanc files must match, meaning you must
    provide the same number of plink2/.lanc files in the same order.

!!! warning

    Either `--plink` or `--plink-list` must be provided, but not both.
    The same applies to `--lanc` and `--lanc-list`. For `--pheno` and
    `--pheno-list` and `--covar` and `--covar-list`, either one may be provided
    or neither (to use all phenotypes/covariates).
