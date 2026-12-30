# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Command-line options shared by several agricola commands.

Each option is defined once here, with its type and help text, and used in a command
signature with its default, e.g. `pheno: Pheno = None`. Options used by a single
command are defined in that command's signature in `commands.py`.
"""

from enum import Enum
from typing import Annotated

import typer

DEFAULT_H2_PRIORS = "0.01,0.255,0.5,0.745,0.99"


class MemoryMode(str, Enum):
    """Memory strategy for binary-trait level 1, from fastest to most memory-efficient."""

    STANDARD = "standard"
    LOW = "low"
    LOWEST = "lowest"


### ─────────────────────────────────────────────────────────────
### Input files
### ─────────────────────────────────────────────────────────────

Plink = Annotated[
    list[str] | None,
    typer.Option(
        help=(
            "Plink2 file prefix. Can be repeated for multiple files, e.g. "
            "--plink chr1 --plink chr2. Provide this or --plink-list, not both."
        ),
    ),
]
PlinkList = Annotated[
    str | None,
    typer.Option(
        help="File with plink2 prefixes, one per line. Provide this or --plink, not both.",
    ),
]
Lanc = Annotated[
    list[str] | None,
    typer.Option(
        help=(
            "Local ancestry .lanc file. Can be repeated for multiple files, e.g. "
            "--lanc chr1.lanc --lanc chr2.lanc. Provide this or --lanc-list, not both. "
            "The .lanc files must match the plink2 files in number and order."
        ),
    ),
]
LancList = Annotated[
    str | None,
    typer.Option(
        help="File with .lanc file paths, one per line. Provide this or --lanc, not both.",
    ),
]
Ancestries = Annotated[str | None, typer.Option(help="Ordered ancestry names, comma-separated")]
PhenoFile = Annotated[str, typer.Option(help="Phenotype file")]
Pheno = Annotated[list[str] | None, typer.Option(help="Phenotype to include in analysis")]
PhenoList = Annotated[
    str | None, typer.Option(help="File containing phenotypes to include in analysis")
]
CovarFile = Annotated[str | None, typer.Option(help="Covariates file")]
Covar = Annotated[list[str] | None, typer.Option(help="Covariate to include in analysis")]
CovarList = Annotated[
    str | None, typer.Option(help="File containing covariates to include in analysis")
]
Catcovar = Annotated[
    list[str] | None, typer.Option(help="Categorical covariate to include in analysis")
]
CatcovarList = Annotated[
    str | None,
    typer.Option(help="File containing categorical covariates to include in analysis"),
]
SamplesFile = Annotated[str | None, typer.Option(help="Samples file")]
ConditionList = Annotated[
    str | None,
    typer.Option(
        help=(
            "File with variant IDs to condition on, one per line: their dosages are added "
            "to the covariates of the association tests"
        )
    ),
]
VariantFile = Annotated[
    str | None, typer.Option(help="File with variants to include, one per line")
]

### ─────────────────────────────────────────────────────────────
### Outputs
### ─────────────────────────────────────────────────────────────

Level0Dir = Annotated[
    str | None,
    typer.Option(help="Directory to save level 0 files to (a temporary folder if omitted)"),
]
Outdir = Annotated[
    str,
    typer.Option(help="Output directory. With --no-overwrite, it must not already exist."),
]
PartitionPhenotypes = Annotated[
    bool,
    typer.Option(
        help=(
            "Whether to write output Parquet files into one folder per phenotype, e.g. "
            "outdir/trait0/part-0_000000.parquet. With many phenotypes this can produce "
            "very small files unless --max-rows is increased."
        ),
    ),
]
MaxRows = Annotated[
    int | None,
    typer.Option(
        help=(
            "Maximum number of rows per phenotype to keep in memory before writing an "
            "output file. Defaults to 5000000 / number of phenotypes."
        ),
    ),
]
Overwrite = Annotated[
    bool,
    typer.Option(
        help=(
            "Whether to overwrite outdir. If true, any existing folders and "
            "files in outdir will be deleted."
        ),
    ),
]

### ─────────────────────────────────────────────────────────────
### Analysis settings
### ─────────────────────────────────────────────────────────────

TraitType = Annotated[str, typer.Option(help="Trait type: quantitative (qt) or binary (bt)")]
TestType = Annotated[str, typer.Option(help="Test type: score or wald")]
H2Prior = Annotated[str, typer.Option(help="SNP heritability priors, comma-separated")]
BlockSize = Annotated[int, typer.Option(help="Number of variants per block")]
Step2BlockSize = Annotated[
    int | None,
    typer.Option(
        min=1,
        help="Number of variants per step 2 block. Default: the largest that fits in "
        "memory, up to 1000.",
    ),
]
Seed = Annotated[int, typer.Option(help="Random seed")]
Loocv = Annotated[
    bool, typer.Option(help="Use leave-one-out cross-validation (only for rare binary traits)")
]
PruneBlocks = Annotated[
    bool,
    typer.Option(
        help=(
            "Whether to sample variants in a dataset in level 0 so that n_variants (mod B) = 0. "
            "This will improve speed with JIT compilations."
        ),
    ),
]
Chrom = Annotated[str | None, typer.Option(help="Chromosome")]
Expression = Annotated[
    str,
    typer.Option(
        help="Gene expression BED file (tensorQTL layout, may be gzipped): chr, start, "
        "end (the TSS), gene ID, then one column per sample",
    ),
]
CisWindow = Annotated[
    int, typer.Option(min=0, help="Test variants within this many base pairs of each TSS")
]
Permutations = Annotated[
    int,
    typer.Option(
        min=0,
        help=(
            "Permutations for gene-level p-values (beta approximation), e.g. 1000; "
            "0 for nominal results only"
        ),
    ),
]
Independent = Annotated[
    bool,
    typer.Option(
        help=(
            "Also find each eGene's independent signals by stepwise conditioning, as in "
            "tensorQTL, written to independent.parquet. Requires --permutations"
        )
    ),
]
Fdr = Annotated[
    float, typer.Option(min=0, max=1, help="False discovery rate defining eGenes for --independent")
]
MinAc = Annotated[
    int,
    typer.Option(
        help=(
            "Legacy minimum minor allele count for both G (ancestry-deconvoluted "
            "genotype) and H (genotype)"
        ),
    ),
]
MinAcG = Annotated[
    int | None,
    typer.Option(help="Minimum minor allele count for ancestry-deconvoluted genotypes"),
]
MinAcH = Annotated[
    int | None, typer.Option(help="Minimum minor allele count for the total genotype")
]
AdjustLanc = Annotated[bool, typer.Option(help="Adjust single variant tests for local ancestry")]
Impute = Annotated[
    bool,
    typer.Option(
        help="Impute quantitative traits in step 2 (must be --no-impute for binary traits)"
    ),
]
PHetThreshold = Annotated[
    float,
    typer.Option(
        help=(
            "Only report the heterogeneous-versus-homogeneous test when P_HET is at "
            "most this value; set to 0 to never report it."
        ),
    ),
]

### ─────────────────────────────────────────────────────────────
### Runtime
### ─────────────────────────────────────────────────────────────

DoublePrecision = Annotated[
    bool,
    typer.Option(
        help=(
            "Force double precision (default single precision) in JAX. This option "
            "can be ignored if the environment variable JAX_ENABLE_X64=True is already set."
        ),
    ),
]
Backend = Annotated[
    str | None,
    typer.Option(
        help=(
            "JAX backend to use, e.g. cpu or cuda. JAX detects the backend automatically; "
            "set this to override it, e.g. to use the CPU when a GPU is available."
        ),
    ),
]
Devices = Annotated[
    int | None,
    typer.Option(
        min=1,
        help=(
            "Number of devices (CPU cores or GPUs) to split step 2 across. Default: all available."
        ),
    ),
]
MemoryModeOption = Annotated[
    MemoryMode, typer.Option(help="Binary-trait level 1 memory strategy: standard, low, or lowest.")
]
Log = Annotated[str | None, typer.Option(help="Log file")]
Verbose = Annotated[bool, typer.Option(help="Log debugging information")]
