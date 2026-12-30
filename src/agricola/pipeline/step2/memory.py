# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Choose step 2's block size from the memory available.

The test kernels run every variant and phenotype of a block at once, and each of these
lanes holds several vectors of length N for each of the K ancestries, so a block needs
about `_BYTES_PER_ANCESTRY * K * N * B * P` bytes. The block size is the largest that
fits in half of the memory limit, up to `_MAX_BLOCK_SIZE`. Larger blocks are not faster
once each device has enough work, so this costs no speed where memory is plentiful and
avoids running out of memory where it is not.
"""

import logging
import os
from pathlib import Path

import jax

logger = logging.getLogger(__name__)

# Bytes per sample, variant, phenotype and ancestry in a block. XLA's memory analysis of
# the kernels gives up to about 38 (the binary score test, 85 bytes at K=2 to 225 at
# K=6); this leaves a margin of about 1.7x.
_BYTES_PER_ANCESTRY = 65

# Fraction of the memory limit a block may use, leaving room for the rest of step 2.
_MEMORY_FRACTION = 0.5

# Block size where memory is plentiful (step 2's earlier default).
_MAX_BLOCK_SIZE = 1000


def _cgroup_memory_limit(
    proc_cgroup: Path = Path("/proc/self/cgroup"), cgroup_root: Path = Path("/sys/fs/cgroup")
) -> int | None:
    """The smallest memory limit on this process's cgroups, or None if there is none.

    On Linux, job schedulers and containers enforce memory limits this way. The limit may be set
    on any ancestor of the process's cgroup, so all of them are checked. Handles both
    cgroup v2 (`memory.max`) and v1 (`memory/.../memory.limit_in_bytes`).

    Args:
        proc_cgroup: The file listing this process's cgroups.
        cgroup_root: Where the cgroup filesystem is mounted.
    """
    try:
        lines = proc_cgroup.read_text().splitlines()
    except OSError:
        return None
    limits = []
    for line in lines:
        _, controllers, path = line.split(":", 2)
        if controllers == "":
            root, name = cgroup_root, "memory.max"
        elif "memory" in controllers.split(","):
            root, name = cgroup_root / "memory", "memory.limit_in_bytes"
        else:
            continue
        directory = root / path.lstrip("/")
        for parent in (directory, *directory.parents):
            if not parent.is_relative_to(root):
                break
            try:
                value = (parent / name).read_text().strip()
            except OSError:
                continue
            if value.isdigit():
                limits.append(int(value))
    return min(limits) if limits else None


def _memory_limit() -> int:
    """Bytes of memory step 2 can use in total: GPU memory, or the job's or machine's RAM."""
    devices = jax.devices()
    stats = devices[0].memory_stats() if devices[0].platform != "cpu" else None
    if stats and "bytes_limit" in stats:
        return stats["bytes_limit"] * len(devices)
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    cgroup_limit = _cgroup_memory_limit()
    return ram if cgroup_limit is None else min(ram, cgroup_limit)


def available_bytes() -> int:
    """Bytes of memory a block may use: a fraction of the memory limit."""
    return int(_MEMORY_FRACTION * _memory_limit())


def lanes_that_fit(n_samples: int, n_ancestries: int) -> int:
    """How many lanes (variants times phenotypes) of a block fit in the memory a block may use.

    Args:
        n_samples: Number of samples N.
        n_ancestries: Number of ancestries K.
    """
    lane_bytes = _BYTES_PER_ANCESTRY * n_ancestries * n_samples
    return available_bytes() // lane_bytes


def auto_block_size(n_samples: int, n_phenotypes: int, n_ancestries: int, n_devices: int) -> int:
    """The largest step 2 block size that fits in memory, up to `_MAX_BLOCK_SIZE`.

    Rounded down to a multiple of the device count when at least one variant per device
    fits, so the devices get equal shares. Never less than one variant.

    Args:
        n_samples: Number of samples N.
        n_phenotypes: Number of phenotypes P.
        n_ancestries: Number of ancestries K.
        n_devices: Number of devices each block is split across.
    """
    block_size = min(lanes_that_fit(n_samples, n_ancestries) // n_phenotypes, _MAX_BLOCK_SIZE)
    if block_size >= n_devices:
        block_size -= block_size % n_devices
    if block_size < 1:
        logger.warning(
            "One variant may not fit in memory with this many samples and phenotypes; "
            "consider fewer phenotypes per run."
        )
    block_size = max(block_size, 1)
    limit_gb = _memory_limit() / 1e9
    logger.info(f"Step 2 block size: {block_size} variants (memory limit {limit_gb:.1f} GB)")
    return block_size
