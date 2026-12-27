# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Shared pytest setup: a JAX compilation cache, three CPU devices and the toy datasets.

Most of the test suite's run time is JAX compiling kernels for each test's array
shapes, not running them. The persistent compilation cache stores compiled kernels on
disk, so later runs skip compiling anything that has not changed. JAX keys each entry
on the exact compiled program, the JAX version and the backend, so a changed kernel is
always recompiled and never served stale.

The cache lives in `.jax_cache/` at the repository root (git-ignored). Set
`JAX_COMPILATION_CACHE_DIR` to use another folder, or delete the folder to clear it.
This only affects the tests, not agricola itself.

JAX also gets three CPU devices, so every step 2 test splits its blocks across devices
(see `agricola.pipeline.step2.devices`). Three does not divide most block lengths, so
the padding is exercised too.
"""

import os
from pathlib import Path

import jax
import pytest

_CACHE_DIR = os.environ.get(
    "JAX_COMPILATION_CACHE_DIR", str(Path(__file__).resolve().parent.parent / ".jax_cache")
)

jax.config.update("jax_compilation_cache_dir", _CACHE_DIR)
# Cache every compiled kernel; the defaults skip quick or small compilations, but in
# the tests those add up.
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
jax.config.update("jax_num_cpu_devices", 3)


### ─────────────────────────────────────────────────────────────
### Toy data
### ─────────────────────────────────────────────────────────────
#
# tests/data holds a small simulated dataset: chromosomes 20-22 for 20 samples, as PLINK2
# files (chr*.pgen/.pvar/.psam) with matching local ancestry (chr*.lanc).

TOY_CHROMOSOMES = (20, 21, 22)


@pytest.fixture
def toy_pgen_datasets():
    """Genotype readers for the toy chromosomes, as used by step 1."""
    from agricola.io.genotypes import PgenData

    return [PgenData(f"tests/data/chr{c}") for c in TOY_CHROMOSOMES]


@pytest.fixture
def toy_lanc_datasets():
    """Genotype and local-ancestry datasets for the toy chromosomes, as used by step 2."""
    from lanctools import LancData

    return [
        LancData(plink_prefix=f"tests/data/chr{c}", lanc_file=f"tests/data/chr{c}.lanc")
        for c in TOY_CHROMOSOMES
    ]
