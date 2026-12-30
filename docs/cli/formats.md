# File Formats

## Inputs

### Genotype

**agricola** accepts genotype files in plink2 .pgen format (with corresponding
.pvar and .psam). Please see the [plink2 documentation](https://www.cog-genomics.org/plink/2.0/) for futher
details. **agricola** accepts either 1) a single pgen file with multiple
chromosomes, or 2) a set of plink2 files, each corresponding to a separate
chromosome.

Missing genotype calls are mean-imputed, as in regenie. Step 1 uses the variant's
mean dosage. Step 2 uses the allele frequency of each haplotype's local ancestry, so
the ancestry-specific genotypes stay consistent.

!!! info

    Extension to other formats such as bgen or vcf is possible but
    is not currently a priority. **agricola** requires phasing information,
    so unphased formats such as .bed are not possible.

!!! warning

    It is assumed that all pgen/pvar files are sorted by chromosome and position.

!!! warning

    Agricola relies on a leave-one-chromosome-out scheme for whole genome
    predictionn. In step 1, multiple chromosomes (ideally all autosomes) must be
    provided.

### Local Ancestry

**agricola** accepts only .lanc files, as defined by admix-kit, for local ancestry.
This format was chosen for its flexibility, low memory overhead, and simplicity.
Please see the [admix-kit documentation](https://kangchenghou.github.io/admix-kit/) for further details.

To make working with this format easier, we introduce the **lanctools**
Python package and CLI tool. **lanctools** can convert RFMix msp.tsv
files or FLARE vcf.gz files into .lanc format. We provide an example below.
Please see the [lanctools documentation](https://frankp-0.github.io/lanctools/) for further details.

```bash
# convert FLARE to .lanc format
lanctools convert-rfmix --file chr1.msp.tsv --plink-prefix chr1 --output chr1.lanc
```

Although most local ancestry inference algorithms produce chromosome-specific files,
you may prefer to work with a single file containing multiple chromosomes.
To do so, first merge pgen files using plink2, then use the `lanctools merge`
command to combine the .lanc files.

```bash
# merge multiple .lanc files
lanctools merge --input chr1.lanc --input chr2.lanc --input chr3.lanc --output chr1_3.lanc
```

### Phenotypes and Covariates

Phenotype and covariate files are expected to be whitespace-delimited text files.
This means that column names may not contain whitespace.
If a header is not provided, it is assumed that the first column is for family IDs
(FID) and the second column is for individual IDs (IID). If a header line
is provided, it must begin with a `#` character and must include "IID" as a
column name. Two valid examples are given below

```
#IID height crp_irnt
sample1 165 -1.23
sample2 175 -2.04
sample3 161 0.81
```

```
sample1 sample1 165 -1.23
sample2 sample2 175 -2.04
sample3 sample3 161 0.81
```

### Gene Expression

`cis` reads gene expression in the BED layout used by tensorQTL: a tab-delimited file,
optionally gzipped, with a header line. The first four columns are the chromosome, start,
end and gene ID; the remaining columns are samples, named by IID in any order. As in a
BED file, positions are 0-based and half-open, so `end` is the transcription start site
(TSS) and `start` is TSS - 1. Values should be normalized (e.g. TMM with an inverse normal
transform per gene) and complete.

```
#chr  start    end      gene_id  sample1  sample2  sample3
1     1000999  1001000  GENE1    -0.42    1.13     0.08
```

## Outputs

### Step 1 Intermediate

Whole-genome leave-one-chromosome-out (LOCO) predictions from step 1 are saved
to the file `{prefix}.pkl`. This file consists of a serialized dictionary,
where keys are chromosomes and values are $(N, P)$ pandas DataFrames with
predictions for each sample and phenotype.

### Step 2 Results

Summary statistics from step 2 of **agricola** are saved into an [Apache Parquet](https://parquet.apache.org/)
file directory specified by `--outdir`. If `--partition-phenotypes` is used (the default), the
output will be e.g.:

```
outdir/
├── _SUCCESS
├── trait0/
│   ├── part-0_000000.parquet
│   ├── part-0_000001.parquet
├── trait1/
│   ├── part-0_000000.parquet
│   ├── part-0_000001.parquet
```

With `--no-partition-phenotypes`, the above would be a flat directory:

```
outdir/
├── _SUCCESS
├── part-0_000000.parquet
├── part-0_000001.parquet
```

The empty `_SUCCESS` file is written only when step 2 finishes. If it is missing,
the run did not complete and the directory may hold partial results. Parquet readers
such as pyarrow and pandas skip files whose names start with `_`.

The parquet files have the following schema:

| Field | Type | Description |
| --- | --- | --- |
| CHR | string | Chromosome |
| BP | int | Genomic position |
| REF | string | Reference allele |
| ALT | string | Alternate allele |
| ID | string | Variant ID |
| N | int | Sample size |
| AF_{anc} | double | Ancestry-specific allele frequency |
| LA_PROP_{anc} | double | Proportion of haplotypes from ancestry anc |
| BETA_{anc} | double | Effect estimate for $\beta_{\text{anc}}$ |
| BETA_HOM | double | Effect estimate for $\beta$ under homogeneous model (all ancestry-specific effects equal)
| LOG10P_HET | double | P-value for test $\beta_{\text{anc}_0}=\cdots=\beta_{\text{anc}_k}=0$ |
| LOG10P_HOM | double | P-value for $\beta=0$ under homogeneous model (all ancestry-specific effects equal) |
| LOG10P_CCT | double | P-value for the Cauchy combination test between the heterogeneous and homogeneous models |
| LOG10P_{anc} | double | P-value for test $\beta_{\text{anc}} = 0$ |
| LOG10P_HET_VS_HOM | double | P-value for the test of whether the heterogeneous model fits the data better than the homogeneous model (`NaN` where `P_HET` is above `--p-het-threshold`; with `--p-het-threshold 0` the test is skipped and the column is all `NaN`) |
| LOG10P_LRT | double | Deprecated alias for `LOG10P_HET_VS_HOM`; retained for compatibility |
| CONVERGED | bool | Binary traits only. Whether every iterative logistic fit used for this row converged (a fit that was not needed counts as converged). Treat rows with `False` with caution |
| phenotype | string | phenotype name (only output if using `--no-partition-phenotypes`) |

### cis Results

`cis` writes two outputs to `--outdir`:

```
outdir/
├── genes.parquet
├── independent.parquet   (with --independent)
├── nominal/
│   ├── _SUCCESS
│   ├── part-0_000000.parquet
```

- `nominal/` has one row per tested gene-variant pair, with the step 2 fields above,
  `gene_id`, and `TSS_DISTANCE` (variant position minus TSS).
- `genes.parquet` has one row per gene (`gene_id`, `chrom`, `tss`), with its lead variant
  (the smallest `LOG10P_CCT`) and that variant's fields, and `N_VARIANTS`, the number of
  variants tested. It also has each ancestry's own lead variant, the one with the
  smallest `LOG10P_{anc}`: `LEAD_{anc}_ID` and `LEAD_{anc}_LOG10P`. Genes with no
  variants in their window have `N_VARIANTS` 0 and empty fields.

With `--permutations`, `genes.parquet` also has gene-level p-values, computed as in
FastQTL and tensorQTL. Each permutation shuffles the samples of every gene's expression
(residualized on the covariates) and keeps the gene's smallest `LOG10P_CCT`; a beta
distribution fitted to these minima gives the p-value of the observed minimum.

| Field | Type | Description |
| --- | --- | --- |
| LOG10P_PERM | double | Empirical p-value: (1 + permutations with a minimum at least as small) / (1 + permutations) |
| BETA_SHAPE1, BETA_SHAPE2 | double | Shape parameters of the beta distribution fitted to the permutation minima (empty if the fit fails, which is possible with few permutations) |
| LOG10P_BETA | double | Gene-level p-value: the observed minimum `LOG10P_CCT` under the fitted beta distribution |
| LOG10Q | double | Storey q-value of `LOG10P_BETA` across genes, with the proportion of null genes estimated at lambda = 0.5 (Benjamini-Hochberg if no gene has a p-value above 0.5). Genes with `LOG10Q` at most log10(0.05) are eGenes at a 5% false discovery rate |
| LOG10P_PERM_{anc}, LOG10P_BETA_{anc}, LOG10Q_{anc} | double | The same for ancestry anc's test: from each permutation's smallest `LOG10P_{anc}`, evaluated at `LEAD_{anc}_LOG10P` (see below) |

#### Independent signals

With `--independent`, `cis` also writes `independent.parquet`, each eGene's independent
signals, found as in tensorQTL's `cis_independent`. eGenes are the genes with a q-value
at most `--fdr`, and the threshold is the largest gene-level p-value (`LOG10P_BETA`)
among them. Starting from each eGene's lead variant, the window is rescanned conditioning
on the variants selected so far (their dosages added to the covariates, with new
permutations), and the new lead is added while its gene-level p-value passes the
threshold. With more than one variant selected, each is then rescanned conditioning on
all the others and kept if that scan's lead still passes. Each row is one signal: the
gene, its `RANK` (order of selection), and the fields of `genes.parquet` for the lead
variant of the scan conditioned on the gene's other signals (q-values are left out, as
each scan has one gene).

#### Ancestry-specific effects

With `--permutations`, each ancestry's gene-level p-value (`LOG10P_BETA_{anc}`, and its
q-value `LOG10Q_{anc}`) tests whether the gene has an eQTL in that ancestry anywhere in its
window, at that ancestry's own lead variant (`LEAD_{anc}_ID`). Different ancestries'
leads may differ, for example because LD differs between ancestries. The
ancestry-specific genotypes come from different haplotypes, so these tests barely depend
on effects in other ancestries. A gene with a small `LOG10Q_{anc}` in one ancestry has an
eQTL in that ancestry. A large one is not evidence of no effect: each ancestry's test uses
only that ancestry's haplotypes, so it has less power than the gene-level CCT test.

The lead variant's own per-ancestry, het, hom and het-vs-hom p-values (`LOG10P_{anc}`,
`LOG10P_HET`, `LOG10P_HOM`, `LOG10P_HET_VS_HOM`) are nominal: they do not account for the
lead being chosen as the most significant variant. They are far too small for genes
without an eQTL, and the per-ancestry tests can be too small even for eGenes when the eQTL
is weak and the lead is a variant in LD with the causal one, so do not use them to call
ancestry-specific effects. `LOG10P_HET_VS_HOM` among eGenes, with a correction across
eGenes (for example Benjamini-Hochberg), indicates effects that differ between
ancestries; for weak eQTLs it may be somewhat too small.
