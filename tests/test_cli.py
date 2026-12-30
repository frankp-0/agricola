# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Tests for the command-line interface and its input-file loading.

- End to end: step1, step2, all-steps and cis run through the CLI on the toy data; cis
  aligns the expression file's samples with the .psam file.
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
from typer.testing import CliRunner

from agricola import cis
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


def test_allsteps_toy(toy_cli_files):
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
    the permutation p-values (so --permutations and --seed reach it)."""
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
        ],
    )
    assert result.exit_code == 0, result.stdout

    covars = pd.read_csv(toy_cli_files["covar_file"], sep="\t").set_index("#IID")
    idx_sample = np.array([psam.index(sample) for sample in kept], dtype=np.uint32)
    datasets, _, _ = load_lanc_data(
        None, str(toy_cli_files["plink_list"]), None, str(toy_cli_files["lanc_list"]), None
    )
    cis(
        datasets,
        expression[kept].to_numpy().T,
        covars.loc[kept].to_numpy(),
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
