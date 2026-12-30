# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Input-file loading helpers for the agricola command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import typer

from ..io.genotypes import PgenData

if TYPE_CHECKING:
    from jaxtyping import Array
    from lanctools import LancData
    from pandas import DataFrame


def list_from_csv(arg: str | None) -> list[str] | None:
    """Split a comma-separated option value into stripped items, or None if not given."""
    return None if arg is None else [x.strip() for x in arg.split(",")]


def load_variants(path: str | None) -> list[str] | None:
    """Variant IDs listed one per line in a file, or None if no file is given."""
    if path is None:
        return None
    with Path(path).open() as file:
        return file.read().splitlines()


def _read_psam(path: str | Path) -> DataFrame:
    """Read a PLINK2 .psam file, with or without a header line.

    Raises:
        ValueError: If there is no IID column or IIDs are duplicated.
    """
    import pandas as pd

    with Path(path).open() as file:
        lines = file.readlines()

    header_line = next((line for line in reversed(lines) if line.startswith("#")), None)
    if header_line is not None:
        cols = header_line.lstrip("#").strip().split()
        df = pd.read_csv(path, sep=r"[ \t]", comment="#", names=cols, engine="python")
    else:
        data_line = next(line for line in lines if not line.startswith("#")).rstrip("\n")
        ncols = len(data_line.split())
        base = ["FID", "IID", "PAT", "MAT", "SEX"]
        if ncols <= len(base):
            names = base[:ncols]
        else:
            names = base + [f"PHENO{i}" for i in range(1, ncols - len(base) + 1)]
        df = pd.read_csv(path, sep=r"[ \t]", header=None, names=names, engine="python")

    if "IID" not in df.columns:
        raise ValueError("IID column not found in psam")
    _check_unique_iids(df, path)
    return df


def load_samples(plinks: list[str], samples_file: str | None) -> tuple[list[str], list[str]]:
    """Read the sample IDs of the genotype files and the subset to analyze.

    Args:
        plinks: PLINK2 file prefixes; samples are read from the first one's .psam file.
        samples_file: File with sample IDs to keep, one per line, or None to keep all.

    Returns:
        The kept sample IDs and all sample IDs, both in .psam order.
    """
    df_psam = _read_psam(plinks[0] + ".psam")
    samples_psam = df_psam["IID"].astype(str).to_list()
    if samples_file is not None:
        with Path(samples_file).open() as file:
            samples_keep = {line.strip() for line in file}
        samples = [sample for sample in samples_psam if sample in samples_keep]
    else:
        samples = samples_psam
    return samples, samples_psam


def _read_pheno_covar(path: str | Path) -> DataFrame:
    """Read a phenotype or covariate file, with or without a header line.

    Raises:
        ValueError: If the file has no value columns or no IID column, or IIDs are
            duplicated.
    """
    import pandas as pd

    with Path(path).open() as file:
        lines = file.readlines()

    header_line = next((line for line in reversed(lines) if line.startswith("#")), None)
    if header_line is not None:
        cols = header_line.lstrip("#").strip().split()
        df = pd.read_csv(path, sep=r"[ \t]", comment="#", names=cols, engine="python")
        if set(df.columns).issubset({"FID", "IID"}):
            raise ValueError("No phenotype columns found")
    else:
        data_line = next(line for line in lines if not line.startswith("#")).rstrip("\n")
        ncols = len(data_line.split())
        if ncols <= 2:
            raise ValueError("No phenotype columns found")
        names = ["FID", "IID"] + [f"PHENO{i}" for i in range(1, ncols - 1)]
        df = pd.read_csv(path, sep=r"[ \t]", header=None, names=names, engine="python")

    if "IID" not in df.columns:
        raise ValueError(f"IID column not found in {path}")
    _check_unique_iids(df, path)
    return df


def _check_unique_iids(df: DataFrame, path: str | Path) -> None:
    """Raise ValueError naming the file if any IID appears more than once."""
    duplicated = df["IID"].astype(str).duplicated(keep=False)
    if duplicated.any():
        examples = sorted(set(df.loc[duplicated, "IID"].astype(str)))[:5]
        raise ValueError(f"Duplicate IIDs in {path}: {', '.join(examples)}")


def _read_list(values: list[str] | None, list_file: str | None, name: str) -> list[str] | None:
    """Values given directly or in a file (one per line), or None if neither is given."""
    if list_file is not None and values is not None:
        raise ValueError(f"Only one of {name} and {name}_list may be provided")
    if list_file is not None:
        with Path(list_file).open() as file:
            return [line.strip() for line in file]
    return values


def load_covariates(
    covar_file: str | None,
    covar: list[str] | None,
    covar_list: str | None,
    catcovar: list[str] | None,
    catcovar_list: str | None,
    samples: list[str],
) -> tuple[Array | None, list[str]]:
    """Load covariates for the given samples, dropping samples with a missing value.

    Categorical covariates are one-hot encoded without their first level.

    Args:
        covar_file: Covariate file, or None for no covariates.
        covar: Covariates to use, or None for all (alternative to covar_list).
        covar_list: File with covariates to use, one per line.
        catcovar: Categorical covariates, a subset of the covariates.
        catcovar_list: File with categorical covariates, one per line.
        samples: Sample IDs to consider, in .psam order.

    Returns:
        Covariates X, (N, C), or None without a covariate file, and the sample IDs kept,
        in .psam order.
    """
    import jax.numpy as jnp
    import pandas as pd

    covariates = _read_list(covar, covar_list, "covar")
    catcovariates = _read_list(catcovar, catcovar_list, "catcovar")
    if not covar_file:
        return None, samples

    df_covar = _read_pheno_covar(covar_file)
    covar_cols = ["IID"]
    if "FID" in df_covar.columns:
        covar_cols.append("FID")
    if covariates is not None:
        missing = [cov for cov in covariates if cov not in df_covar.columns]
        if missing:
            raise ValueError(f"Requested covariates missing from covar file: {missing}")
        covar_cols.extend(covariates)
    else:
        covar_cols.extend(col for col in df_covar.columns if col not in {"IID", "FID"})
    df_covar = df_covar[covar_cols]

    sample_intersection = set(samples) & set(df_covar["IID"].astype(str))
    samples = [sample for sample in samples if sample in sample_intersection]
    df_covar = df_covar[df_covar["IID"].astype(str).isin(samples)]  # pyright: ignore
    df_covar = df_covar.dropna()  # pyright: ignore

    sample_intersection = set(df_covar["IID"].astype(str))
    samples = [sample for sample in samples if sample in sample_intersection]

    df_covar["IID"] = pd.Categorical(df_covar["IID"].astype(str), categories=samples, ordered=True)
    df_covar = df_covar.sort_values(by="IID").reset_index(drop=True)  # pyright: ignore[reportCallIssue]
    df_covar_noid = df_covar.drop("IID", axis=1).drop("FID", axis=1, errors="ignore")
    dummies = pd.get_dummies(df_covar_noid, columns=catcovariates, drop_first=True, dtype=float)
    X = jnp.asarray(dummies.to_numpy())
    return X, samples


def load_pheno_and_covars(
    pheno_file: str,
    covar_file: str | None,
    pheno: list[str] | None,
    pheno_list: str | None,
    covar: list[str] | None,
    covar_list: str | None,
    catcovar: list[str] | None,
    catcovar_list: str | None,
    samples_sub: list[str],
) -> tuple[Array, Array | None, list[str], list[str]]:
    """Load phenotypes and covariates for the samples present in all input files.

    Categorical covariates are one-hot encoded without their first level. Samples with
    a missing covariate are dropped; missing phenotype values are kept as NaN.

    Args:
        pheno_file: Phenotype file.
        covar_file: Covariate file, or None for no covariates.
        pheno: Phenotypes to use, or None for all (alternative to pheno_list).
        pheno_list: File with phenotypes to use, one per line.
        covar: Covariates to use, or None for all (alternative to covar_list).
        covar_list: File with covariates to use, one per line.
        catcovar: Categorical covariates, a subset of the covariates.
        catcovar_list: File with categorical covariates, one per line.
        samples_sub: Sample IDs to consider, in .psam order.

    Returns:
        Phenotypes Y, (N, P), covariates X, (N, C) or None, the phenotype names, and the
        sample IDs kept, in .psam order.
    """
    import jax.numpy as jnp
    import pandas as pd

    df_pheno = _read_pheno_covar(pheno_file)
    sample_intersection = set(samples_sub) & set(df_pheno["IID"].astype(str))
    samples = [sample for sample in samples_sub if sample in sample_intersection]

    phenotypes = _read_list(pheno, pheno_list, "pheno")
    X, samples = load_covariates(covar_file, covar, covar_list, catcovar, catcovar_list, samples)

    df_pheno = df_pheno[df_pheno["IID"].astype(str).isin(samples)]
    df_pheno["IID"] = pd.Categorical(df_pheno["IID"].astype(str), categories=samples, ordered=True)
    df_pheno = df_pheno.sort_values("IID").reset_index(drop=True)  # pyright: ignore[reportCallIssue]
    if phenotypes is not None:
        df_pheno = df_pheno[["IID", *phenotypes]]
    Y = jnp.asarray(df_pheno.drop("IID", axis=1).drop("FID", axis=1, errors="ignore").to_numpy())
    phenotypes = df_pheno.drop("IID", axis=1).drop("FID", axis=1, errors="ignore").columns.to_list()
    return Y, X, phenotypes, samples


def load_expression(path: str, samples: list[str]) -> tuple[DataFrame, DataFrame, list[str]]:
    """Read gene expression in tensorQTL's BED layout, for the samples present in it.

    The file (optionally gzipped) has the columns chr, start, end and gene ID, then one
    column per sample. As in a BED file, positions are 0-based and half-open, so the TSS
    is the `end` column (`start` = TSS - 1).

    Args:
        path: Expression BED file.
        samples: Sample IDs to consider, in .psam order.

    Returns:
        The expression, one row per gene and one column per kept sample; the genes
        (`gene_id`, `chrom`, `tss`); and the kept sample IDs, in .psam order.
    """
    import pandas as pd

    bed = pd.read_csv(path, sep="\t")
    if bed.shape[1] < 5:
        raise ValueError(f"{path} must have chr, start, end, gene ID and sample columns")
    sample_columns = [str(c) for c in bed.columns[4:]]
    if len(set(sample_columns)) != len(sample_columns):
        raise ValueError(f"Sample IDs are duplicated in {path}")
    bed.columns = [*bed.columns[:4], *sample_columns]
    genes = pd.DataFrame(
        {
            "gene_id": bed.iloc[:, 3].astype(str),
            "chrom": bed.iloc[:, 0].astype(str),
            "tss": bed.iloc[:, 2].astype("int64"),
        }
    )
    in_bed = set(sample_columns)
    samples = [sample for sample in samples if sample in in_bed]
    return pd.DataFrame(bed.loc[:, samples]), genes, samples


def load_lanc_data(
    plink_prefix: list[str] | None,
    plink_list: str | None,
    lanc_file: list[str] | None,
    lanc_list: str | None,
    ancestries: list[str] | None,
) -> tuple[list[LancData], list[str], list[str]]:
    """Open matching PLINK2 and .lanc files as local-ancestry datasets.

    Args:
        plink_prefix: PLINK2 file prefixes (alternative to plink_list).
        plink_list: File with PLINK2 prefixes, one per line.
        lanc_file: .lanc files, in the same order as the PLINK2 files (alternative to
            lanc_list).
        lanc_list: File with .lanc file paths, one per line.
        ancestries: Ancestry names in .lanc order, or None for the names in the files.

    Returns:
        The datasets, the PLINK2 prefixes and the .lanc paths.
    """
    from lanctools import LancData

    if plink_prefix and plink_list:
        raise typer.BadParameter("Specify either --plink OR --plink-list, not both")
    if lanc_file and lanc_list:
        raise typer.BadParameter("Specify either --lanc OR --lanc-list, not both")
    if plink_prefix is None:
        if plink_list is None:
            raise typer.BadParameter("Specify one of --plink or --plink-list")
        with Path(plink_list).open() as file:
            plinks = [line.strip() for line in file if line.strip()]
    else:
        plinks = plink_prefix
    if lanc_file is None:
        if lanc_list is None:
            raise typer.BadParameter("Specify one of --lanc or --lanc-list")
        with Path(lanc_list).open() as file:
            lancs = [line.strip() for line in file if line.strip()]
    else:
        lancs = lanc_file
    if len(lancs) != len(plinks):
        raise typer.BadParameter(
            f"Number of lanc files ({len(lancs)}) must match number of plink "
            f"prefixes ({len(plinks)}), in the same order"
        )

    import logging

    logger = logging.getLogger("agricola")
    logger.info("Loading local ancestry data")
    datasets = [
        LancData(plink_prefix=plinks[i], lanc_file=lancs[i], ancestries=ancestries)
        for i in range(len(plinks))
    ]
    logger.info("Local ancestry data loaded\n")
    return datasets, plinks, lancs


def load_pgen_data(
    plink_prefix: list[str] | None,
    plink_list: str | None,
) -> tuple[list[PgenData], list[str]]:
    """Open PLINK2 genotype readers, without local ancestry.

    Args:
        plink_prefix: PLINK2 file prefixes (alternative to plink_list).
        plink_list: File with PLINK2 prefixes, one per line.

    Returns:
        The genotype readers and the PLINK2 prefixes.
    """
    if plink_prefix and plink_list:
        raise typer.BadParameter("Specify either --plink OR --plink-list, not both")
    if plink_prefix is None:
        if plink_list is None:
            raise typer.BadParameter("Specify one of --plink or --plink-list")
        with Path(plink_list).open() as file:
            plinks = [line.strip() for line in file if line.strip()]
    else:
        plinks = plink_prefix

    return [PgenData(plink) for plink in plinks], plinks
