# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Output writers used by agricola pipelines."""

from pathlib import Path

import pyarrow as pa
import pyarrow.dataset as ds

# Written on successful completion. Parquet readers skip files starting with "_".
SUCCESS_MARKER = "_SUCCESS"


class ParquetRotatingWriter:
    """Buffer PyArrow tables and write them as rotating Parquet fragments."""

    def __init__(
        self,
        output_dir: Path,
        partition_phenotype: bool = True,
        max_rows: int = 5_000_000,
    ):
        """Create the output directory, which must not already exist.

        Args:
            output_dir: Directory for the Parquet files.
            partition_phenotype: Write one subdirectory per phenotype.
            max_rows: Number of buffered rows (all phenotypes) that triggers a write.
        """
        self.output_dir = output_dir
        self.max_rows = max_rows
        self.buffer: list[pa.Table] = []
        self.buffer_rows = 0
        self.partition_phenotype = partition_phenotype
        self.idx = 0

        output_dir.mkdir(parents=True, exist_ok=False)

    def __enter__(self) -> "ParquetRotatingWriter":
        """Use the writer as a context manager."""
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Write remaining rows and mark success, or on an error discard them."""
        if exc_type is None:
            self.close()
        else:
            # Do not flush on error; the missing _SUCCESS marker flags the output as incomplete.
            self.buffer.clear()
            self.buffer_rows = 0

    def write(self, table: pa.Table) -> None:
        """Buffer a table, writing the buffer once it reaches `max_rows` rows."""
        self.buffer.append(table)
        self.buffer_rows += table.num_rows

        if self.buffer_rows >= self.max_rows:
            self.flush()

    def flush(self) -> None:
        """Write the buffered tables as new Parquet files and empty the buffer."""
        if not self.buffer:
            return

        partitioning = ["phenotype"] if self.partition_phenotype else None
        ds.write_dataset(
            data=self.buffer,
            base_dir=self.output_dir,
            format="parquet",
            basename_template=f"part-{{i}}_{self.idx:06d}.parquet",
            partitioning=partitioning,
            max_partitions=5000,
            max_open_files=5000,
            existing_data_behavior="overwrite_or_ignore",
            # Write rows in the order they were produced, so output is reproducible run to
            # run. Without this, PyArrow's threaded writer may reorder rows (no speed cost).
            preserve_order=True,
        )

        self.buffer.clear()
        self.buffer_rows = 0
        self.idx += 1

    def close(self) -> None:
        """Flush remaining rows and write an empty _SUCCESS marker to the output directory."""
        self.flush()
        (self.output_dir / SUCCESS_MARKER).touch()
