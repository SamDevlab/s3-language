"""Register bounded scientific kernels on top of the S3 Compute toolkit."""

from __future__ import annotations

from pathlib import Path

from bootstrap.s3 import KernelDefinition, S3ComputeRuntime, S3ComputeToolkit, ValueDomain

_ROOT = Path(__file__).resolve().parents[2]


def create_scientific_toolkit(
    *,
    backend: str = "native",
    runtime: S3ComputeRuntime | None = None,
) -> S3ComputeToolkit:
    source = (_ROOT / "examples" / "compute" / "stencil5point.s3").read_text(
        encoding="utf-8"
    )
    toolkit = S3ComputeToolkit(runtime, backend=backend)
    toolkit.register(
        KernelDefinition(
            name="stencil5point",
            source=source,
            symbol="stencil5point_step",
            value_domain=ValueDomain(0, 255),
            halo_cells=1,
            halo_rows=1,
        )
    )
    return toolkit
