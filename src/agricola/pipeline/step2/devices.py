# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Split each step 2 block's variants across devices (CPU cores or GPUs).

Variants are tested independently, so a block can be split along its variant axis:
each device runs the same compiled kernel on its share of the variants. The kernels
record which axis of each argument holds the variants (`make_blockwise`); arguments
without one, such as the phenotypes and covariates, are copied to every device.
"""

from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from ...statistics.common import KernelResult


@cache
def _variant_mesh(n_devices: int) -> Mesh:
    """A one-axis mesh of the first `n_devices` devices."""
    return Mesh(np.asarray(jax.devices()[:n_devices]), ("variants",))


def run_on_devices(kernel, args: tuple, n_devices: int) -> KernelResult:
    """Run a block-wise kernel with the block's variants split evenly across devices.

    The variant axis is padded to a multiple of `n_devices` and the padding is dropped
    from the result. Padded variants have zero genotypes and fail the allele count
    filters, so they never affect the real ones.

    Args:
        kernel: Block-wise kernel from `make_blockwise`.
        args: The kernel's positional arguments.
        n_devices: Number of devices to split the block across.
    """
    if n_devices == 1:
        return kernel(*args)

    axes = kernel.variant_axes
    n_variants = next(
        arg.shape[axis] for arg, axis in zip(args, axes, strict=True) if axis is not None
    )
    n_padding = -n_variants % n_devices
    mesh = _variant_mesh(n_devices)

    split_args = []
    for arg, axis in zip(args, axes, strict=True):
        if axis is None:
            split_args.append(arg)
            continue
        if n_padding:
            widths = [(0, 0)] * arg.ndim
            widths[axis] = (0, n_padding)
            arg = jnp.pad(arg, widths)
        spec: list[str | None] = [None] * arg.ndim
        spec[axis] = "variants"
        split_args.append(jax.device_put(arg, NamedSharding(mesh, PartitionSpec(*spec))))

    result = kernel(*split_args)
    return jax.tree.map(lambda x: x[:n_variants], result)
