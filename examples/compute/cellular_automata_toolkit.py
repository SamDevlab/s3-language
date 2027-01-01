"""Register the five S3 cellular automata for the lightweight toolkit."""

from __future__ import annotations

from pathlib import Path

from bootstrap.s3 import KernelDefinition, S3ComputeRuntime, S3ComputeToolkit

_ROOT = Path(__file__).resolve().parents[2]


def _source(name: str) -> str:
    return (_ROOT / "examples" / "compute" / name).read_text(encoding="utf-8")


def create_cellular_toolkit(
    *,
    backend: str = "native",
    runtime: S3ComputeRuntime | None = None,
) -> S3ComputeToolkit:
    """Build an explicit registry without changing the V1 adapter."""

    toolkit = S3ComputeToolkit(runtime, backend=backend)
    conway_source = _source("conway.s3")
    line_source = _source("rule30_110.s3")
    cyclic_source = _source("cyclic_ternary.s3")
    toolkit.register(
        KernelDefinition(
            name="conway",
            source=conway_source,
            symbol="conway_step",
            valid_states=(0, 1),
        )
    )
    toolkit.register(
        KernelDefinition(
            name="highlife",
            source=conway_source,
            symbol="highlife_step",
            valid_states=(0, 1),
        )
    )
    toolkit.register(
        KernelDefinition(
            name="rule30",
            source=line_source,
            symbol="rule30_step",
            valid_states=(0, 1),
            required_height=1,
            halo_cells=1,
        )
    )
    toolkit.register(
        KernelDefinition(
            name="rule110",
            source=line_source,
            symbol="rule110_step",
            valid_states=(0, 1),
            required_height=1,
            halo_cells=1,
        )
    )
    toolkit.register(
        KernelDefinition(
            name="cyclic_ternary",
            source=cyclic_source,
            symbol="cyclic_ternary_step",
            valid_states=(0, 1, 2),
        )
    )
    return toolkit
