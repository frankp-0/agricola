# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Tests for the command-line interface and its input-file loading.

- End to end: step1, step2, all-steps and cis run through the CLI on the toy data; cis
  aligns the expression file's samples with the .psam file; --condition-list adds the
  listed variants' dosages to the covariates of step2 and cis.
- Input loading: sample filtering in .psam order, categorical covariates, and rejection
  of duplicate IIDs and mismatched plink/lanc file counts.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import typer
from pgenlib import PgenReader
from typer.testing import CliRunner

from agricola import cis, step2
from agricola.cli import app
from agricola.cli.data import load_lanc_data, load_pheno_and_covars, load_samples
from agricola.validation.common import _prepare_x

runner = CliRunner()


@pytest.fixture
def toy_cli_files(tmp_path: Path):
    """Phenotype, covariate and file-list inputs for the toy data, written to tmp_path."""
    N = 20
    P = 4
    C = 2

    # Phenotypes
    pheno_file = tmp_path / "pheno.tsv"
    key0 = jax.random.key(8899134)
    df_traits = pd.DataFrame(jax.random.normal(key0, shape=(N, P)))
    df_traits.columns = ["trait" + str(i) for i in range(0, 4)]
    df_traits.insert(0, "#IID", [f"Sample_{i + 1}" for i in range(len(df_traits))])  # pyright: ignore
    df_traits.to_csv(pheno_file, sep="\t", index=False, header=True)

    # Covariates
    covar_file = tmp_path / "covar.tsv"
    key1 = jax.random.key(13100)
    df_covars = pd.DataFrame(jax.random.normal(key1, shape=(N, C)))
    df_covars.columns = ["covar" + str(i) for i in range(0, 2)]
    df_covars.insert(0, "#IID", [f"Sample_{i + 1}" for i in range(len(df_covars))])  # pyright: ignore
    df_covars.to_csv(covar_file, sep="\t", index=False, header=True)

    # Plinks file
    plinks = ["tests/data/chr" + str(chr) for chr in range(20, 23)]
    plinks_file = tmp_path / "plinks.txt"
    with open(plinks_file, "w") as f:
        for plink in plinks:
            f.write(f"{plink}\n")

    # lancs file
    lancs = ["tests/data/chr" + str(chr) + ".lanc" for chr in range(20, 23)]
    lancs_file = tmp_path / "lancs.txt"
    with open(lancs_file, "w") as f:
        for lanc in lancs:
            f.write(f"{lanc}\n")

    return {
        "pheno_file": str(pheno_file),
        "covar_file": str(covar_file),
        "plink_list": plinks_file,
        "lanc_list": lancs_file,
        "step1_prefix": str(tmp_path / "step1"),
        "outdir": str(tmp_path / "result"),
    }


def test_step1_toy(toy_cli_files):
    result = runner.invoke(
        app,
        [
            "step1",
            "--plink-list",
            toy_cli_files["plink_list"],
            "--output",
            toy_cli_files["step1_prefix"],
            "--pheno-file",
            toy_cli_files["pheno_file"],
            "--covar-file",
            toy_cli_files["covar_file"],
        ],
    )
    assert result.exit_code == 0


def test_categorical_covariate_omits_reference_level(toy_cli_files):
    covars = pd.read_csv(toy_cli_files["covar_file"], sep="\t")
    covars["site"] = ["A", "B"] * (len(covars) // 2)
    covars[["#IID", "site"]].to_csv(toy_cli_files["covar_file"], sep="\t", index=False)

    Y, X, _, _ = load_pheno_and_covars(
        toy_cli_files["pheno_file"],
        toy_cli_files["covar_file"],
        None,
        None,
        ["site"],
        None,
        ["site"],
        None,
        [f"Sample_{i + 1}" for i in range(len(covars))],
    )

    assert X is not None
    assert X.shape == (len(covars), 1)
    assert set(jnp.unique(X).tolist()) == {0.0, 1.0}
    _prepare_x(X, Y.shape[0])


def test_step2_toy(toy_cli_files):
    debug_dump_path = Path(toy_cli_files["outdir"]).parent / "step2-debug.npz"
    result = runner.invoke(
        app,
        [
            "step2",
            "--plink-list",
            toy_cli_files["plink_list"],
            "--lanc-list",
            toy_cli_files["lanc_list"],
            "--step1-prefix",
            "tests/data/step1_pred",
            "--outdir",
            toy_cli_files["outdir"],
            "--pheno-file",
            toy_cli_files["pheno_file"],
            "--covar-file",
            toy_cli_files["covar_file"],
            "--p-het-threshold",
            "0",
            "--min-ac",
            "1",
            "--debug-dump-path",
            str(debug_dump_path),
        ],
    )
    assert result.exit_code == 0
    with np.load(debug_dump_path) as debug_dump:
        assert debug_dump["test_func_name"].item().endswith("qt_score_lanc")


def test_allsteps_toy(toy_cli_files, tmp_path):
    """all-steps runs end to end, with step 2 conditioned on a variant."""
    (tmp_path / "condition.txt").write_text("22:17559085:A:G\n")
    result = runner.invoke(
        app,
        [
            "all-steps",
            "--plink-list",
            toy_cli_files["plink_list"],
            "--lanc-list",
            toy_cli_files["lanc_list"],
            "--outdir",
            toy_cli_files["outdir"],
            "--pheno-file",
            toy_cli_files["pheno_file"],
            "--covar-file",
            toy_cli_files["covar_file"],
            "--min-ac",
            "1",
            "--condition-list",
            str(tmp_path / "condition.txt"),
        ],
    )
    assert result.exit_code == 0

    parquet_files = sorted(Path(toy_cli_files["outdir"]).glob("trait*/*.parquet"))
    assert len(parquet_files) == 4
    for parquet_file in parquet_files:
        table = pq.read_table(parquet_file)
        assert table.num_rows > 0
        assert {"CHR", "BP", "ID", "N"} <= set(table.column_names)
        assert "phenotype" not in table.column_names
        assert set(table.column("CHR").to_pylist()) == {"20", "21", "22"}


def _dosages(variants: list[str], kept: list[int]) -> np.ndarray:
    """Dosages of the given variants for the kept .psam rows, read with pgenlib and
    mean-imputed over those rows, (N, len(variants))."""
    columns = []
    for variant in variants:
        chrom = variant.split(":")[0]
        with open(f"tests/data/chr{chrom}.pvar") as pvar:
            ids = [line.split("\t")[2] for line in pvar if not line.startswith("#")]
        reader = PgenReader(f"tests/data/chr{chrom}.pgen".encode())
        dosage = np.empty(reader.get_raw_sample_ct(), np.int8)
        reader.read(ids.index(variant), dosage)
        dosage = dosage[kept].astype(float)
        dosage[dosage < 0] = dosage[dosage >= 0].mean()
        columns.append(dosage)
    return np.column_stack(columns)


def test_condition_list_adds_dosages_to_step2_covariates(toy_cli_files, tmp_path):
    """step2 with --condition-list (variants on two chromosome files) equals the Python
    step2 given the covariates plus the variants' dosages, read independently; each
    conditioning variant's own hom test is then NaN (its dosage is a covariate)."""
    variants = ["22:17559085:A:G", "20:3306474:T:C"]
    (tmp_path / "condition.txt").write_text("\n".join(variants) + "\n")
    common = ["--min-ac", "1", "--no-partition-phenotypes"]
    result = runner.invoke(
        app,
        [
            "step2",
            "--plink-list",
            toy_cli_files["plink_list"],
            "--lanc-list",
            toy_cli_files["lanc_list"],
            "--pheno-file",
            toy_cli_files["pheno_file"],
            "--covar-file",
            toy_cli_files["covar_file"],
            "--condition-list",
            str(tmp_path / "condition.txt"),
            "--outdir",
            str(tmp_path / "cli"),
            *common,
        ],
    )
    assert result.exit_code == 0, result.stdout

    pheno = pd.read_csv(toy_cli_files["pheno_file"], sep="\t").set_index("#IID")
    covars = pd.read_csv(toy_cli_files["covar_file"], sep="\t").set_index("#IID")
    X = np.column_stack([covars.to_numpy(), _dosages(variants, list(range(20)))])
    datasets, _, _ = load_lanc_data(
        None, str(toy_cli_files["plink_list"]), None, str(toy_cli_files["lanc_list"]), None
    )
    step2(
        datasets,
        pheno.to_numpy(),
        X,
        None,
        tmp_path / "api",
        pheno.columns.tolist(),
        min_ac=1,
        partition_phenotype=False,
    )
    cli = pd.read_parquet(tmp_path / "cli").sort_values(by=["phenotype", "ID"])
    api = pd.read_parquet(tmp_path / "api").sort_values(by=["phenotype", "ID"])
    pd.testing.assert_frame_equal(cli.reset_index(drop=True), api.reset_index(drop=True))
    assert cli.loc[cli["ID"].isin(variants), "LOG10P_HOM"].isna().all()


def test_step2_binary_release_smoke(toy_cli_files):
    pheno = pd.read_csv(toy_cli_files["pheno_file"], sep="\t")
    pheno["trait0"] = (pheno["trait0"] > pheno["trait0"].median()).astype(int)
    pheno.to_csv(toy_cli_files["pheno_file"], sep="\t", index=False)

    result = runner.invoke(
        app,
        [
            "step2",
            "--plink-list",
            toy_cli_files["plink_list"],
            "--lanc-list",
            toy_cli_files["lanc_list"],
            "--outdir",
            toy_cli_files["outdir"],
            "--pheno-file",
            toy_cli_files["pheno_file"],
            "--covar-file",
            toy_cli_files["covar_file"],
            "--pheno",
            "trait0",
            "--trait-type",
            "bt",
            "--min-ac",
            "1",
        ],
    )
    assert result.exit_code == 0, result.stdout

    parquet_files = sorted(Path(toy_cli_files["outdir"]).glob("trait0/*.parquet"))
    assert parquet_files
    table = pq.read_table(parquet_files[0])
    assert table.num_rows > 0


def test_cis_aligns_expression_samples_with_psam(toy_cli_files, tmp_path):
    """The expression file lists samples in reverse order and lacks Sample_3; the CLI
    gives the same results as the Python function on correctly aligned inputs, including
    the permutation p-values (so --permutations and --seed reach it) and conditioning
    (--condition-list dosages, read independently, for the kept samples only)."""
    rng = np.random.default_rng(3)
    psam = [f"Sample_{i + 1}" for i in range(20)]
    kept = [sample for sample in psam if sample != "Sample_3"]
    expression = pd.DataFrame(rng.normal(size=(2, len(kept))), columns=kept)
    genes = pd.DataFrame(
        {"gene_id": ["GENE_A", "GENE_B"], "chrom": ["22", "20"], "tss": [30_000_000, 10_000_000]}
    )
    bed = pd.DataFrame(
        {
            "#chr": genes["chrom"],
            "start": genes["tss"] - 1,
            "end": genes["tss"],
            "gene_id": genes["gene_id"],
        }
    )
    bed = pd.concat([bed, expression[kept[::-1]]], axis=1)
    bed.to_csv(tmp_path / "expression.bed.gz", sep="\t", index=False)
    (tmp_path / "condition.txt").write_text("20:3306474:T:C\n")

    result = runner.invoke(
        app,
        [
            "cis",
            "--plink-list",
            toy_cli_files["plink_list"],
            "--lanc-list",
            toy_cli_files["lanc_list"],
            "--expression",
            str(tmp_path / "expression.bed.gz"),
            "--covar-file",
            toy_cli_files["covar_file"],
            "--outdir",
            str(tmp_path / "cli"),
            "--cis-window",
            "8000000",
            "--min-ac",
            "1",
            "--permutations",
            "20",
            "--seed",
            "7",
            "--condition-list",
            str(tmp_path / "condition.txt"),
        ],
    )
    assert result.exit_code == 0, result.stdout

    covars = pd.read_csv(toy_cli_files["covar_file"], sep="\t").set_index("#IID")
    idx_sample = np.array([psam.index(sample) for sample in kept], dtype=np.uint32)
    datasets, _, _ = load_lanc_data(
        None, str(toy_cli_files["plink_list"]), None, str(toy_cli_files["lanc_list"]), None
    )
    dosage = _dosages(["20:3306474:T:C"], [int(i) for i in idx_sample])
    cis(
        datasets,
        expression[kept].to_numpy().T,
        np.column_stack([covars.loc[kept].to_numpy(), dosage]),
        genes,
        tmp_path / "api",
        window=8_000_000,
        min_ac=1,
        idx_sample=idx_sample,
        permutations=20,
        seed=7,
    )
    cli = pd.read_parquet(tmp_path / "cli" / "genes.parquet")
    api = pd.read_parquet(tmp_path / "api" / "genes.parquet")
    pd.testing.assert_frame_equal(cli, api)
    # The conditioned variant's hom test is explained by the covariates
    nominal = pd.read_parquet(tmp_path / "cli" / "nominal")
    conditioned = nominal.loc[nominal["ID"] == "20:3306474:T:C", "LOG10P_HOM"]
    assert len(conditioned) and conditioned.isna().all()


def test_cis_independent_writes_signals(toy_cli_files, tmp_path):
    """--independent and --fdr reach cis: with no eGenes at a tiny FDR, the signals table
    is written with its key columns and no rows."""
    genes = pd.DataFrame({"#chr": ["22"], "start": [29_999_999], "end": [30_000_000]})
    expression = pd.DataFrame(
        np.random.default_rng(1).normal(size=(1, 20)),
        columns=[f"Sample_{i + 1}" for i in range(20)],
    )
    bed = pd.concat([genes.assign(gene_id="GENE_A"), expression], axis=1)
    bed.to_csv(tmp_path / "expression.bed", sep="\t", index=False)
    result = runner.invoke(
        app,
        [
            "cis",
            "--plink-list",
            toy_cli_files["plink_list"],
            "--lanc-list",
            toy_cli_files["lanc_list"],
            "--expression",
            str(tmp_path / "expression.bed"),
            "--outdir",
            str(tmp_path / "out"),
            "--cis-window",
            "8000000",
            "--min-ac",
            "1",
            "--permutations",
            "20",
            "--independent",
            "--fdr",
            "1e-12",
        ],
    )
    assert result.exit_code == 0, result.stdout
    signals = pd.read_parquet(tmp_path / "out" / "independent.parquet")
    assert list(signals.columns) == ["gene_id", "RANK"] and signals.empty


def test_load_samples_filters_in_psam_order(tmp_path):
    samples_file = tmp_path / "keep.txt"
    samples_file.write_text("Sample_5\nSample_2\nnot_in_psam\n")
    samples, samples_psam = load_samples(["tests/data/chr20"], str(samples_file))
    assert samples == ["Sample_2", "Sample_5"]
    assert samples_psam[:2] == ["Sample_1", "Sample_2"]


def test_load_lanc_data_rejects_count_mismatch():
    plinks = [f"tests/data/chr{c}" for c in (20, 21)]
    with pytest.raises(typer.BadParameter, match="must match number of plink"):
        load_lanc_data(plinks, None, ["tests/data/chr20.lanc"], None, None)


def test_duplicate_iids_in_pheno_file_rejected(tmp_path):
    pheno_file = tmp_path / "pheno.tsv"
    pheno_file.write_text("#IID\ty\nSample_1\t0.1\nSample_2\t0.2\nSample_1\t0.3\n")
    with pytest.raises(ValueError, match=r"Duplicate IIDs.*Sample_1"):
        load_pheno_and_covars(
            str(pheno_file), None, None, None, None, None, None, None, ["Sample_1", "Sample_2"]
        )
