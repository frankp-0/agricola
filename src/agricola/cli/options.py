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
            "Plink2 file prefix. "
            "This option can be repeated to specify multiple files. "
            "This option OR --plink-list must be provided (not both). "
            "Example: --plink-prefix chr1 --plink-prefix chr2"
        ),
    ),
]
PlinkList = Annotated[
    str | None,
    typer.Option(
        help=(
            "File containing plink2 prefixes, one per line. "
            "This option OR --plink-prefix must be provided (not both). "
        ),
    ),
]
Lanc = Annotated[
    list[str] | None,
    typer.Option(
        help=(
            "Local ancestry .lanc file. "
            "This option can be repeated to specify multiple files. "
            "This option OR --lanc-list must be provided (not both). "
            "Example: --lanc-file chr1.lanc --plink-prefix chr2.lanc"
        ),
    ),
]
LancList = Annotated[
    str | None,
    typer.Option(
        help=(
            "File containing .lanc file paths, one per line. "
            "This option OR --lanc-file must be provided (not both). "
        ),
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
VariantFile = Annotated[
    str | None, typer.Option(help="File with variants to include, one per line")
]

### ─────────────────────────────────────────────────────────────
### Outputs
### ─────────────────────────────────────────────────────────────

Level0Dir = Annotated[str | None, typer.Option(help=("Directory to save level 0 files to"))]
Outdir = Annotated[
    str,
    typer.Option(help=("Output directory. If --no-overwrite, this directory must not exist. ")),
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
            "Jax backend to use (e.g. --backend cpu or --backend cuda. Jax automatically "
            "detects the correct backend, but this can be specified to e.g. use "
            "cpu instead of cuda devices. "
        ),
    ),
]
MemoryModeOption = Annotated[
    MemoryMode, typer.Option(help="Ridge memory strategy: standard, low, or lowest.")
]
Log = Annotated[str | None, typer.Option(help=("Log file"))]
Verbose = Annotated[bool, typer.Option()]
