# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Genotype and local-ancestry access helpers."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array
from lanctools import LancData
from numpy.typing import NDArray
from pgenlib import PgenReader, PvarReader


class PgenData:
    """Genotype and variant data backed directly by a PLINK2 fileset."""

    def __init__(self, plink_prefix: str):
        """Open the .pgen and .pvar files of a PLINK2 fileset.

        Args:
            plink_prefix: Path to the fileset without extension.
        """
        self.pgen = PgenReader(bytes(plink_prefix + ".pgen", "utf8"))
        self.pvar = PvarReader(bytes(plink_prefix + ".pvar", "utf8"))
        self.plink_prefix = plink_prefix
        self._closed = False

    def close(self) -> None:
        """Release the underlying PLINK readers."""
        if not self._closed:
            self.pgen.close()
            self.pvar.close()
            self._closed = True

    def get_dosages(self, indices: NDArray[np.uint32]) -> NDArray[np.int8]:
        """Alternate allele dosages for a set of variants, (N, B), with -9 where missing.

        Read as int8, a quarter of the memory of int32 and an eighth of int32 alleles.
        """
        if self._closed:
            raise RuntimeError("PgenData is closed")
        dosages = np.empty((len(indices), self.pgen.get_raw_sample_ct()), dtype=np.int8)
        self.pgen.read_list(indices, dosages)
        return dosages.T


def impute_dosages(G: Array) -> Array:
    """Replace missing calls with the variant's mean dosage over the observed samples.

    Args:
        G: Allele dosages, negative where missing (pgenlib uses -9), (N, B).

    Returns:
        Dosages as floats with missing calls mean-imputed, as in regenie, (N, B).
    """
    observed = G >= 0
    G = jnp.where(observed, G, 0.0)
    mean = G.sum(axis=0) / jnp.maximum(observed.sum(axis=0), 1)
    return jnp.where(observed, G, mean)


@partial(jax.jit, static_argnames="n_ancestries")
def deconvolve(geno: Array, lanc: Array, n_ancestries: int) -> tuple[Array, Array]:
    """Split phased genotypes by local ancestry.

    A missing allele is replaced by the allele frequency of its haplotype's ancestry
    among the observed haplotypes, the ancestry-specific version of mean imputation.

    Args:
        geno: Allele on each haplotype, negative where missing (pgenlib uses -9),
            (N, B, 2). Any integer type; counts are summed in int32 or wider.
        lanc: Ancestry of each haplotype, (N, B, 2).
        n_ancestries: Number of ancestries K.

    Returns:
        Alternate allele count on the haplotypes of each ancestry, (N, B, K), and the
        number of haplotypes of each ancestry, (N, B, K).
    """
    ancestry = lanc[..., None] == jnp.arange(n_ancestries)  # (N, B, 2, K)
    observed = geno >= 0
    alleles = jnp.where(observed, geno, 0)
    allele_count = jnp.sum(ancestry * (alleles * observed)[..., None], axis=(0, 2))
    haplotype_count = jnp.sum(ancestry * observed[..., None], axis=(0, 2))
    frequency = allele_count / jnp.maximum(haplotype_count, 1)  # (B, K)
    alleles = jnp.where(observed, alleles, jnp.sum(ancestry * frequency[:, None, :], axis=-1))
    return jnp.sum(ancestry * alleles[..., None], axis=2), jnp.sum(ancestry, axis=2)


def get_geno_lanc_deconv(
    dataset: LancData, indices: NDArray[np.uint32], idx_sample: Array | None = None
) -> tuple[Array, Array]:
    """Read a block's genotypes and local ancestry and split the genotypes by ancestry.

    Args:
        dataset: Genotype and local ancestry dataset.
        indices: Variant indices of the block, (B,).
        idx_sample: Rows of the .psam file to use, (N,), or None for all. Missing
            alleles are imputed from these samples only.

    Returns:
        See `deconvolve`.
    """
    geno = jnp.asarray(dataset.get_geno(indices))
    lanc = jnp.asarray(dataset.get_lanc(indices))
    if idx_sample is not None:
        geno, lanc = geno[idx_sample], lanc[idx_sample]
    return deconvolve(geno, lanc, len(dataset.ancestries))


def condition_dosages(
    datasets: list[LancData], variants: list[str], idx_sample: NDArray[np.uint32] | None = None
) -> np.ndarray:
    """Dosages of the variants to condition on, to add to the covariates.

    Args:
        datasets: Genotype and local-ancestry datasets to look the variants up in.
        variants: Variant IDs, each in exactly one dataset.
        idx_sample: Rows of the .psam file to use, (N,), or None for all. Missing calls
            are mean-imputed over these samples.

    Returns:
        Alternate allele dosages, in the order of `variants`, (N, len(variants)).

    Raises:
        ValueError: If a variant is in no dataset, or in more than one.
    """
    from .variants import get_variant_indices

    found: dict[str, list[tuple[LancData, np.uint32]]] = {variant: [] for variant in variants}
    for dataset in datasets:
        for index in get_variant_indices(dataset, variants):
            variant_id = dataset.pvar.get_variant_id(index).decode("utf8")
            found[variant_id].append((dataset, index))
    missing = [variant for variant, places in found.items() if not places]
    repeated = [variant for variant, places in found.items() if len(places) > 1]
    if missing:
        raise ValueError(f"Variants to condition on not found: {', '.join(missing)}")
    if repeated:
        raise ValueError(f"Variants to condition on found more than once: {', '.join(repeated)}")

    columns = []
    for variant in variants:
        dataset, index = found[variant][0]
        alleles = np.asarray(dataset.get_geno(np.array([index], dtype=np.uint32)))[:, 0, :]
        if idx_sample is not None:
            alleles = alleles[idx_sample]
        # A dosage is missing if either allele is
        columns.append(np.where((alleles >= 0).all(axis=1), alleles.sum(axis=1), -1))
    return np.asarray(impute_dosages(jnp.asarray(np.stack(columns, axis=1))), dtype=np.float64)
