# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""The command line interface for agricola.

Options shared by several commands are defined once in `options.py`. Heavy imports
(JAX, the pipeline) happen inside the commands, so `--help` stays fast.
"""

from __future__ import annotations

import pickle
from typing import Annotated

import typer

from .data import (
    list_from_csv,
    load_covariates,
    load_expression,
    load_lanc_data,
    load_pgen_data,
    load_pheno_and_covars,
    load_samples,
    load_variants,
)
from .options import (
    DEFAULT_H2_PRIORS,
    AdjustLanc,
    Ancestries,
    Backend,
    BlockSize,
    Catcovar,
    CatcovarList,
    Chrom,
    CisWindow,
    ConditionList,
    Covar,
    CovarFile,
    CovarList,
    Devices,
    DoublePrecision,
    Expression,
    Fdr,
    H2Prior,
    Impute,
    Independent,
    Lanc,
    LancList,
    Level0Dir,
    Log,
    Loocv,
    MaxRows,
    MemoryMode,
    MemoryModeOption,
    MinAc,
    MinAcG,
    MinAcH,
    Outdir,
    Overwrite,
    PartitionPhenotypes,
    Permutations,
    Pheno,
    PhenoFile,
    PhenoList,
    PHetThreshold,
    Plink,
    PlinkList,
    PruneBlocks,
    SamplesFile,
    Seed,
    Step2BlockSize,
    TestType,
    TraitType,
    VariantFile,
    Verbose,
)
from .runtime import (
    get_options_msg,
    get_version,
    logger,
    print_welcome,
    report_devices,
    set_cpu_devices,
    setup_logging,
)

app = typer.Typer(help="agricola CLI")


### ─────────────────────────────────────────────────────────────
### Steps shared by the commands
### ─────────────────────────────────────────────────────────────


def _set_double_precision(double_precision: bool) -> None:
    """Switch JAX to double precision if requested. Must run before JAX computes."""
    import jax

    if double_precision:
        jax.config.update("jax_enable_x64", True)


def _load_samples_and_traits(
    plinks: list[str],
    samples_file: str | None,
    pheno_file: str,
    covar_file: str | None,
    pheno: list[str] | None,
    pheno_list: str | None,
    covar: list[str] | None,
    covar_list: str | None,
    catcovar: list[str] | None,
    catcovar_list: str | None,
):
    """Load phenotypes and covariates for the samples kept in all input files.

    Returns:
        Y (N, P), X (N, C) or None, the phenotype names, the kept sample IDs in psam
        order, and their row indices in the psam file.
    """
    import numpy as np

    samples, samples_psam = load_samples(plinks, samples_file)
    Y, X, phenotypes, samples = load_pheno_and_covars(
        pheno_file,
        covar_file,
        pheno,
        pheno_list,
        covar,
        covar_list,
        catcovar,
        catcovar_list,
        samples,
    )
    idx_sample = np.where(np.isin(samples_psam, samples))[0].astype(np.uint32)
    return Y, X, phenotypes, samples, idx_sample


def _condition(X, condition_list: str | None, datasets, idx_sample):
    """Covariates with the dosages of the variants in `condition_list` appended."""
    if condition_list is None:
        return X
    import numpy as np

    from ..io.genotypes import condition_dosages

    variants = load_variants(condition_list) or []
    logger.info("Conditioning on %d variants from %s", len(variants), condition_list)
    dosages = condition_dosages(datasets, variants, idx_sample)
    return dosages if X is None else np.column_stack([X, dosages])


def _parse_h2_priors(h2_prior: str):
    """The comma-separated SNP heritability priors as a JAX array."""
    import jax.numpy as jnp

    return jnp.asarray([float(x) for x in h2_prior.split(",")])


def _cv_masks_and_step1_key(seed: int, n_samples: int):
    """Five-fold cross-validation masks and the random key for step 1, from one seed."""
    import jax

    from ..pipeline.step1.cross_validation import get_cv_mask

    key_cv, key_step1 = jax.random.split(jax.random.key(seed))
    train_mask, test_mask = get_cv_mask(n_samples, 5, key_cv)
    return train_mask, test_mask, key_step1


### ─────────────────────────────────────────────────────────────
### App
### ─────────────────────────────────────────────────────────────


@app.callback(invoke_without_command=True)
def main(
    version_flag: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show the agricola version and exit",
        is_eager=True,
    ),
) -> None:
    """Show the welcome banner, or the version with --version."""
    if version_flag:
        typer.echo(f"agricola {get_version()}")
        raise typer.Exit()
    print_welcome()


@app.command()
def step1(
    *,
    plink: Plink = None,
    plink_list: PlinkList = None,
    level0_dir: Level0Dir = None,
    output: Annotated[
        str,
        typer.Option(
            help="Output prefix. Step 1 predictions will be serialized and written to {output}.pkl"
        ),
    ],
    pheno_file: PhenoFile,
    pheno: Pheno = None,
    pheno_list: PhenoList = None,
    covar_file: CovarFile = None,
    covar: Covar = None,
    covar_list: CovarList = None,
    catcovar: Catcovar = None,
    catcovar_list: CatcovarList = None,
    samples_file: SamplesFile = None,
    variant_file: VariantFile = None,
    h2_prior: H2Prior = DEFAULT_H2_PRIORS,
    block_size: BlockSize = 1000,
    seed: Seed = 100,
    trait_type: TraitType = "qt",
    loocv: Loocv = False,
    double_precision: DoublePrecision = False,
    prune_blocks: PruneBlocks = True,
    backend: Backend = None,
    log: Log = None,
    memory_mode: MemoryModeOption = MemoryMode.STANDARD,
    verbose: Verbose = False,
) -> None:
    """Run step 1: whole-genome regression, writing LOCO predictions to {output}.pkl."""
    setup_logging(log, verbose)
    report_devices(backend)
    logger.debug(get_options_msg(locals()))
    _set_double_precision(double_precision)

    from ..pipeline.step1 import step1

    # Load data
    datasets, plinks = load_pgen_data(plink, plink_list)
    variants = load_variants(variant_file)
    h2_prior_arr = _parse_h2_priors(h2_prior)
    Y, X, phenotypes, samples, idx_sample = _load_samples_and_traits(
        plinks,
        samples_file,
        pheno_file,
        covar_file,
        pheno,
        pheno_list,
        covar,
        covar_list,
        catcovar,
        catcovar_list,
    )
    logger.info("Datasets loaded")

    # Run step 1
    train_mask, test_mask, key_step1 = _cv_masks_and_step1_key(seed, len(Y))
    step1_predictions = step1(
        datasets=datasets,
        Y=Y,
        X=X,
        phenotypes=phenotypes,
        train_mask=train_mask,
        test_mask=test_mask,
        h2_prior=h2_prior_arr,
        trait_type=trait_type,
        loocv=loocv,
        B=block_size,
        idx_sample=idx_sample,
        variants=variants,
        level0_dir=level0_dir,
        prune_blocks=prune_blocks,
        key=key_step1,
        memory_mode=memory_mode.value,
    )

    for _, i in enumerate(step1_predictions):
        step1_predictions[i].index = samples

    # Write predictions
    with open(output + ".pkl", "wb") as f:
        pickle.dump(step1_predictions, f)


@app.command()
def step2(
    *,
    plink: Plink = None,
    plink_list: PlinkList = None,
    lanc: Lanc = None,
    lanc_list: LancList = None,
    ancestries: Ancestries = None,
    step1_prefix: Annotated[
        str | None,
        typer.Option(
            help=(
                "Read step 1 predictions from {prefix}.pkl. If not provided, agricola "
                "does not condition on whole-genome predictions."
            ),
        ),
    ] = None,
    outdir: Outdir,
    overwrite: Overwrite = False,
    pheno_file: PhenoFile,
    pheno: Pheno = None,
    pheno_list: PhenoList = None,
    covar_file: CovarFile = None,
    covar: Covar = None,
    covar_list: CovarList = None,
    catcovar: Catcovar = None,
    catcovar_list: CatcovarList = None,
    samples_file: SamplesFile = None,
    variant_file: VariantFile = None,
    condition_list: ConditionList = None,
    chrom: Chrom = None,
    block_size: Step2BlockSize = None,
    min_ac: MinAc = 50,
    min_ac_g: MinAcG = None,
    min_ac_h: MinAcH = None,
    trait_type: TraitType = "qt",
    test_type: TestType = "score",
    adjust_lanc: AdjustLanc = True,
    impute: Impute = False,
    p_het_threshold: PHetThreshold = 1.0,
    double_precision: DoublePrecision = False,
    partition_phenotypes: PartitionPhenotypes = True,
    max_rows: MaxRows = None,
    debug_dump_path: Annotated[
        str | None,
        typer.Option(
            help=(
                "Developer option: write the selected statistics kernel inputs for the "
                "first variant block to this .npz file"
            ),
        ),
    ] = None,
    devices: Devices = None,
    backend: Backend = None,
    log: Log = None,
    verbose: Verbose = False,
) -> None:
    """Run step 2: local-ancestry-aware association tests, written to --outdir."""
    setup_logging(log, verbose)
    set_cpu_devices(devices)
    report_devices(backend)
    logger.debug(get_options_msg(locals()))
    _set_double_precision(double_precision)

    from ..pipeline.step2 import step2

    # Load data
    ancestries_list = list_from_csv(ancestries)
    lanc_datasets, plinks, _ = load_lanc_data(plink, plink_list, lanc, lanc_list, ancestries_list)
    variants = load_variants(variant_file)
    Y, X, phenotypes, samples, idx_sample = _load_samples_and_traits(
        plinks,
        samples_file,
        pheno_file,
        covar_file,
        pheno,
        pheno_list,
        covar,
        covar_list,
        catcovar,
        catcovar_list,
    )

    X = _condition(X, condition_list, lanc_datasets, idx_sample)

    # Load step1 predictions
    if step1_prefix is not None:
        with open(step1_prefix + ".pkl", "rb") as file:
            step1_predictions = pickle.load(file)
        for _, i in enumerate(step1_predictions):
            step1_predictions[i] = step1_predictions[i].loc[samples]
    else:
        step1_predictions = None
        logger.info(
            "--step1-prefix is not provided. Agricola will not condition on "
            "whole-genome regression.\n"
        )

    # Run step 2
    step2(
        datasets=lanc_datasets,
        Y=Y,
        X=X,
        step1_predictions=step1_predictions,
        outdir=outdir,
        phenotypes=phenotypes,
        trait_type=trait_type,
        test_type=test_type,
        chrom=chrom,
        B=block_size,
        min_ac=min_ac,
        idx_sample=idx_sample,
        variants=variants,
        adjust_lanc=adjust_lanc,
        impute=impute,
        overwrite=overwrite,
        partition_phenotype=partition_phenotypes,
        max_rows=max_rows,
        p_het_threshold=p_het_threshold,
        min_ac_g=min_ac_g,
        min_ac_h=min_ac_h,
        devices=devices,
        debug_dump_path=debug_dump_path,
    )


@app.command()
def cis(
    *,
    plink: Plink = None,
    plink_list: PlinkList = None,
    lanc: Lanc = None,
    lanc_list: LancList = None,
    ancestries: Ancestries = None,
    expression: Expression,
    outdir: Outdir,
    overwrite: Overwrite = False,
    covar_file: CovarFile = None,
    covar: Covar = None,
    covar_list: CovarList = None,
    catcovar: Catcovar = None,
    catcovar_list: CatcovarList = None,
    samples_file: SamplesFile = None,
    variant_file: VariantFile = None,
    condition_list: ConditionList = None,
    chrom: Chrom = None,
    cis_window: CisWindow = 1_000_000,
    permutations: Permutations = 0,
    seed: Seed = 100,
    independent: Independent = False,
    fdr: Fdr = 0.05,
    block_size: Step2BlockSize = None,
    min_ac: MinAc = 50,
    min_ac_g: MinAcG = None,
    min_ac_h: MinAcH = None,
    test_type: TestType = "score",
    adjust_lanc: AdjustLanc = True,
    double_precision: DoublePrecision = False,
    devices: Devices = None,
    backend: Backend = None,
    log: Log = None,
    verbose: Verbose = False,
) -> None:
    """Map cis-eQTLs: test each gene against the variants near its TSS, written to --outdir."""
    setup_logging(log, verbose)
    set_cpu_devices(devices)
    report_devices(backend)
    logger.debug(get_options_msg(locals()))
    _set_double_precision(double_precision)

    import numpy as np

    from ..pipeline.cis import cis

    ancestries_list = list_from_csv(ancestries)
    lanc_datasets, plinks, _ = load_lanc_data(plink, plink_list, lanc, lanc_list, ancestries_list)
    variants = load_variants(variant_file)
    samples, samples_psam = load_samples(plinks, samples_file)
    expression_df, genes, samples = load_expression(expression, samples)
    X, samples = load_covariates(covar_file, covar, covar_list, catcovar, catcovar_list, samples)
    Y = expression_df[samples].to_numpy().T
    idx_sample = np.where(np.isin(samples_psam, samples))[0].astype(np.uint32)
    X = _condition(X, condition_list, lanc_datasets, idx_sample)
    logger.info("Testing %d genes in %d samples\n", len(genes), len(samples))

    cis(
        datasets=lanc_datasets,
        Y=Y,
        X=X,
        genes=genes,
        outdir=outdir,
        window=cis_window,
        permutations=permutations,
        seed=seed,
        independent=independent,
        fdr=fdr,
        test_type=test_type,
        chrom=chrom,
        B=block_size,
        min_ac=min_ac,
        idx_sample=idx_sample,
        variants=variants,
        adjust_lanc=adjust_lanc,
        overwrite=overwrite,
        min_ac_g=min_ac_g,
        min_ac_h=min_ac_h,
        devices=devices,
    )


@app.command()
def all_steps(
    *,
    plink: Plink = None,
    plink_list: PlinkList = None,
    lanc: Lanc = None,
    lanc_list: LancList = None,
    level0_dir: Level0Dir = None,
    ancestries: Ancestries = None,
    pheno_file: PhenoFile,
    pheno: Pheno = None,
    pheno_list: PhenoList = None,
    covar_file: CovarFile = None,
    covar: Covar = None,
    covar_list: CovarList = None,
    catcovar: Catcovar = None,
    catcovar_list: CatcovarList = None,
    outdir: Outdir,
    overwrite: Overwrite = False,
    samples_file: SamplesFile = None,
    variant_file1: Annotated[
        str | None, typer.Option(help="File with variants to include in step 0/1, one per line")
    ] = None,
    variant_file2: Annotated[
        str | None, typer.Option(help="File with variants to include in step 2, one per line")
    ] = None,
    condition_list: ConditionList = None,
    chrom: Chrom = None,
    h2_prior: H2Prior = DEFAULT_H2_PRIORS,
    block_size1: Annotated[int, typer.Option(help="Number of variants per block in step 1")] = 1000,
    block_size2: Step2BlockSize = None,
    min_ac: MinAc = 50,
    min_ac_g: MinAcG = None,
    min_ac_h: MinAcH = None,
    seed: Seed = 100,
    trait_type: TraitType = "qt",
    test_type: TestType = "score",
    loocv: Loocv = False,
    adjust_lanc: AdjustLanc = True,
    impute: Impute = False,
    p_het_threshold: PHetThreshold = 1.0,
    double_precision: DoublePrecision = False,
    prune_blocks: PruneBlocks = True,
    partition_phenotypes: PartitionPhenotypes = True,
    max_rows: MaxRows = None,
    devices: Devices = None,
    backend: Backend = None,
    log: Log = None,
    memory_mode: MemoryModeOption = MemoryMode.STANDARD,
    verbose: Verbose = False,
) -> None:
    """Run step 1 and step 2 in one go, without writing the step 1 predictions."""
    setup_logging(log, verbose)
    set_cpu_devices(devices)
    report_devices(backend)
    logger.debug(get_options_msg(locals()))
    _set_double_precision(double_precision)

    from ..pipeline.step1 import step1
    from ..pipeline.step2 import step2

    # Catch bad impute early
    if trait_type == "bt" and impute:
        raise typer.BadParameter("Binary traits must use --no-impute")

    # Load data
    ancestries_list = list_from_csv(ancestries)
    datasets, plinks, _ = load_lanc_data(plink, plink_list, lanc, lanc_list, ancestries_list)
    pgen_datasets, _ = load_pgen_data(plink, plink_list)
    variants1 = load_variants(variant_file1)
    variants2 = load_variants(variant_file2)
    h2_prior_arr = _parse_h2_priors(h2_prior)
    Y, X, phenotypes, samples, idx_sample = _load_samples_and_traits(
        plinks,
        samples_file,
        pheno_file,
        covar_file,
        pheno,
        pheno_list,
        covar,
        covar_list,
        catcovar,
        catcovar_list,
    )

    # Run step 1
    train_mask, test_mask, key_step1 = _cv_masks_and_step1_key(seed, len(Y))
    step1_predictions = step1(
        datasets=pgen_datasets,
        Y=Y,
        X=X,
        phenotypes=phenotypes,
        train_mask=train_mask,
        test_mask=test_mask,
        h2_prior=h2_prior_arr,
        trait_type=trait_type,
        loocv=loocv,
        B=block_size1,
        idx_sample=idx_sample,
        variants=variants1,
        level0_dir=level0_dir,
        prune_blocks=prune_blocks,
        key=key_step1,
        memory_mode=memory_mode.value,
    )

    # Run step 2, conditioned on the --condition-list variants (step 1 is not)
    step2(
        datasets=datasets,
        Y=Y,
        X=_condition(X, condition_list, datasets, idx_sample),
        step1_predictions=step1_predictions,
        outdir=outdir,
        phenotypes=phenotypes,
        trait_type=trait_type,
        test_type=test_type,
        chrom=chrom,
        B=block_size2,
        min_ac=min_ac,
        idx_sample=idx_sample,
        variants=variants2,
        adjust_lanc=adjust_lanc,
        impute=impute,
        overwrite=overwrite,
        partition_phenotype=partition_phenotypes,
        max_rows=max_rows,
        p_het_threshold=p_het_threshold,
        min_ac_g=min_ac_g,
        min_ac_h=min_ac_h,
        devices=devices,
    )


def main_entry() -> None:
    """Console entry point: run the CLI and print errors without a traceback."""
    try:
        app()
    except Exception as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    main_entry()
