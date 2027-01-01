# Proposed future execution-observer contract

**Status: proposal only.** This contract is not implemented in the current compiler and does not imply that live sessions can inspect runtime values. The current experiment controls execution through the existing synchronous pre-instruction observer and can reconstruct only an observer-derived logical call stack.

## Minimal API shape

```text
DebugExecutionSession.launch(program, limits) -> SessionId
pause(SessionId) -> PauseResult
resume(SessionId) -> SessionState
step(SessionId, INSTRUCTION | OVER | OUT) -> SessionState
snapshot(SessionId) -> ImmutableSnapshot
call_stack(ImmutableSnapshot) -> frames
inspect_value(ImmutableSnapshot, ValueHandle) -> Value | Unsupported
terminate(SessionId) -> SessionState
```

The names are illustrative. A launch returns an opaque, unguessable session identity and a protocol version. Every command and event carries that identity and a monotonically increasing sequence number. A client must not be able to address another session by reusing a frame, snapshot, or value handle.

## Semantics and state

- The lifecycle is `CREATED → INITIALIZING → RUNNING ↔ PAUSED → TERMINATING → TERMINATED`; failures and resource-limit exits are terminal states with a reason. Invalid transitions return typed errors and never report success without an effect.
- `pause` is cooperative: it acknowledges `PAUSED` only after execution reaches a documented safe observer point. It may return `pending` while running toward that point; it is not an asynchronous interruption guarantee.
- `resume` continues from the acknowledged point. `INSTRUCTION` stops at the next observable instruction; `OVER` uses call depth to skip nested calls; `OUT` stops after leaving the current logical frame. All three report the actual stop reason and location, or a terminal result.
- A snapshot is immutable and bound to one paused session, one stop sequence, and one snapshot ID. A later resume does not mutate it; operations using a stale or foreign snapshot fail explicitly.
- `call_stack` returns logical frames only where the execution observer can establish them. It must label their provenance and must not imply native stack-frame access.
- `inspect_value` is capability-gated. The API must not promise values unless the runtime exposes stable, typed handles at a safe point. Handles are valid only for their snapshot; unsupported values return `UNSUPPORTED`, not a fabricated placeholder.

## Bounds, errors, and compatibility

Launch parameters must include enforceable limits for source size, instruction count, call depth, wall time, event rate, snapshot bytes, and value serialization. IPC messages are versioned, size-limited, session-scoped, and rejected on duplicate or out-of-order sequence numbers. Termination and disconnect must release the worker within a bounded timeout.

Errors should distinguish at least invalid state, stale handle, unsupported capability, resource limit, timeout, worker failure, and protocol/version mismatch. Capabilities are negotiated at initialization; absence of a capability must never be inferred as an empty successful result. The observer contract should be additive and versioned, preserve existing compilation/execution behavior when unused, and avoid changing S3 source-language semantics or ABI.

This API is for trusted local debugging, not a sandbox. Any future untrusted-code execution requires a separate OS-level isolation design and security review.

## Native-debugging environment result

The campaign's read-only VM check found GDB unavailable; `readelf` and `objdump` were present, while the root filesystem was full. No packages were installed and no VM files were removed. Consequently no GDB inferior, native breakpoint, instruction-step, register, or source-debugging proof was possible. Static ELF tools alone do not qualify native debugging.
