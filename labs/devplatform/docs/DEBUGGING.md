# Hosted trace and debugging capability boundary

This document describes the hosted compiler/IR targets included in the S3 Developer Platform lab.

## What the current compiler exposes

The source-repository capability survey at `2eab8a43f07b7fc842c4036ea0fb0203a9d41d6c` verified that `bootstrap.s3.pipeline.compile_source` returns IR and S3 Assembly, and that the IR emulator's private `_execute_function` passes an observer through nested calls. This SHA is historical evidence only. The S3 lab loads the current checkout through `labs._shared.compiler.compiler_root()` and tests the adapter against that current revision.

The callback runs before an instruction. The recorder emits `INSTRUCTION_STARTED` at that point and emits `INSTRUCTION_EXECUTED` only after the same frame advances or returns. If execution raises, it emits `INSTRUCTION_FAILED` and a runtime error at the observed source location. Traces do not contain register or local-variable values.

## Honest debugger scope

The callback is synchronous and has no suspend/resume contract. There is no public live frame or value API. For the postmortem trace adapter, consequently:

- `LIVE_STEPPING=UNSUPPORTED`
- `VALUE_SNAPSHOTS=UNSUPPORTED`
- `SOURCE_BREAKPOINTS=POSTMORTEM_FILTER_ONLY`
- `DEBUGGING_MODE=POSTMORTEM_TRACE_DEBUGGER`

The postmortem session and DAP layer navigate recorded events. `next`, `stepIn`, `stepOut`, and `stepBack` move a trace cursor; none resumes or rewinds a running S3 process. Breakpoints are verified only if an exact source line or function exists in recorded events. The separate `s3-live` target in PR #3 uses the observer for hosted IR stepping but still has no runtime-value or memory inspection.

## DAP subset

The wire protocol follows the official [Debug Adapter Protocol](https://microsoft.github.io/debug-adapter-protocol/): JSON messages framed by byte-counted `Content-Length` headers. The adapter supports `initialize`, `launch` of a trace file, `setBreakpoints`, `setFunctionBreakpoints`, `configurationDone`, `threads`, `stackTrace`, `scopes`, `variables` (recorded event metadata only), `continue` (navigate to the next recorded breakpoint/end), `next`, `stepIn`, `stepOut`, `stepBack`, and `disconnect`. Requests such as live `pause`, expression evaluation, mutation, and memory reads fail explicitly.
