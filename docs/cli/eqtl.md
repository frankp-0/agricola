# eQTL Mapping

`agricola cis` maps cis-eQTLs with the same local-ancestry-aware tests as step 2. It
takes gene expression in tensorQTL's BED layout (see
[File Formats](formats.md#gene-expression)), one file per tissue or cell type.

## Bulk expression

Prepare expression as for tensorQTL or GTEx: normalize counts across samples (for example
TMM), keep genes expressed in most samples, and apply an inverse normal transform to each
gene. Use genetic principal components and expression principal components (or factors
such as PEER) as covariates.

## Single-cell expression (pseudobulk)

agricola does not read single-cell data directly. Aggregate it into one pseudobulk
expression file per cell type with an existing tool, then run `agricola cis` on each.

1. **Sum the raw counts of each gene over each donor's cells of the cell type** (sum, do
   not average). decoupler's
   [`get_pseudobulk`](https://decoupler.readthedocs.io/en/v1.9.2/generated/decoupler.get_pseudobulk.html)
   does this from an AnnData object, with options to drop donors with too few cells or
   counts.
2. **Drop donors with no or very few cells of the cell type.** Their expression is
   mostly counting noise. Keep the threshold low: in agricola's simulations, where every
   donor had at least 20 cells, also dropping donors with fewer than 50 or 100 cells
   found fewer eGenes.
3. **Normalize:** compute each donor's library size from all genes, before filtering
   genes; keep genes expressed in most donors; take log counts per million; and apply an
   inverse normal transform to each gene.
4. **Covariates:** genetic principal components (or admixture proportions) and
   expression principal components computed within the cell type. In agricola's
   simulations, adding 10 expression PCs to pseudobulk found as many eGenes as bulk
   expression without them.
5. **Run `agricola cis` once per cell type,** with `--permutations` for eGenes (and
   `--independent` for independent signals). Each run's q-values control the false
   discovery rate within that cell type.

```bash
agricola cis --plink-list plinks.txt --lanc-list lancs.txt \
  --expression pseudobulk.B_cells.bed.gz --covar-file covariates.B_cells.tsv \
  --outdir results/B_cells --permutations 1000
```

agricola fits linear models to the normalized expression. It does not model counts
directly (negative binomial or Poisson models, as in jaxQTL) or individual cells (as in
SAIGE-QTL).
