# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Runtime and environment helpers for the agricola CLI."""

from __future__ import annotations

import logging
import os
import sys
from importlib.metadata import PackageNotFoundError, version

from rich.console import Console

logger = logging.getLogger("agricola")
logging.getLogger("jax").setLevel(logging.WARNING)
logging.getLogger("numba").setLevel(logging.WARNING)
logging.getLogger("jax._src.xla_bridge").setLevel(logging.CRITICAL)
console = Console()


def get_version() -> str:
    """The installed agricola version, or "unknown" when not installed."""
    try:
        return version("agricola")
    except PackageNotFoundError:
        return "unknown"


def get_options_msg(options: dict[str, str]) -> str:
    """Format a command's option values for the debug log, one per line."""
    option_msg = ["Command options:"]
    for key, value in options.items():
        option_msg.append(f"  {key} = {value}")
    return "\n".join(option_msg) + "\n"


def print_welcome() -> None:
    """Print the agricola banner with its version."""
    console.print(
        f"[bold]agricola[/bold] v{get_version()}\n"
        "[dim]Run --help to see available commands.[/dim]\n"
    )


def setup_logging(log_file: str | None, verbose: bool = False) -> None:
    """Send log messages to the console and, optionally, to a log file.

    Args:
        log_file: Log file path, replaced if it exists, or None for console only.
        verbose: Log debug messages with timestamps and source locations.
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    log_format = (
        "%(asctime)s %(levelname)-8s %(name)s:%(lineno)d %(message)s"
        if verbose
        else "%(levelname)s: %(message)s"
    )
    formatter = logging.Formatter(log_format)
    root_logger.handlers.clear()
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    if log_file:
        if os.path.exists(log_file):
            os.remove(log_file)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)


def set_cpu_devices(devices: int | None) -> None:
    """Give JAX one CPU device per usable core, or `devices` of them.

    JAX treats the CPU as a single device by default, so step 2 could not split blocks
    across cores. This must run before JAX starts its backend (before `report_devices`).

    Args:
        devices: Number of CPU devices, or None for the number of CPU cores this
            process may use (on Linux, this respects job scheduler and container CPU limits).
    """
    import jax

    if devices is None:
        sched_getaffinity = getattr(os, "sched_getaffinity", None)
        devices = len(sched_getaffinity(0)) if sched_getaffinity else (os.cpu_count() or 1)
    try:
        jax.config.update("jax_num_cpu_devices", devices)
    except RuntimeError:
        # JAX has already started, e.g. when the CLI is called from Python: keep its devices
        logger.debug("JAX already started; keeping its CPU devices.")


def report_devices(backend: str | None = None):
    """Select the JAX backend and log the backend and devices in use.

    Args:
        backend: JAX backend to use (e.g. "cpu"), or None for JAX's default. Falls back
            to the default, with a warning, if the backend is not available.
    """
    import jax

    if backend is not None:
        try:
            devices = jax.devices(backend)
        except RuntimeError:
            logger.warning(f"backend {backend} not available; using {jax.default_backend()}.\n")
            devices = jax.devices()
        else:
            jax.config.update("jax_platform_name", backend)
    else:
        devices = jax.devices()

    backend_default = jax.default_backend()
    logger.info(f"Using JAX backend: {backend_default}\n")
    for device in devices:
        logger.info(f"Using device: {device}")
