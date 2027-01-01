"""Read-only chronological trace filtering and summaries."""

from __future__ import annotations

from collections import Counter

from .schema import TraceDocument


def summarize_trace(trace: TraceDocument) -> dict[str, object]:
    trace.validate()
    counts = Counter(event.kind for event in trace.events)
    functions = sorted({event.function for event in trace.events if event.function is not None})
    source_locations = sum(event.source_location is not None for event in trace.events)
    return {
        "trace_id": trace.trace_id,
        "compiler_sha": trace.compiler_sha,
        "program_source_sha256": trace.program_source_sha256,
        "execution_mode": trace.execution_mode,
        "termination": trace.termination,
        "truncated": trace.truncated,
        "event_count": len(trace.events),
        "source_mapped_event_count": source_locations,
        "functions": functions,
        "event_counts": dict(sorted(counts.items())),
    }


def chronological_events(trace: TraceDocument, *, function: str | None = None) -> tuple[dict[str, object], ...]:
    trace.validate()
    return tuple(
        event.to_dict() for event in trace.events
        if function is None or event.function == function
    )
