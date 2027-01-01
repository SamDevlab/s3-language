# S3 Live Debugger for VS Code

This adapter runs a trusted local `.s3` file in a separate worker process using the current checkout's synchronous pre-instruction observer. It is a live adapter, separate from the postmortem trace debugger.

## Setup

Open a workspace in the S3 checkout and install this local extension from `labs/devplatform/integrations/vscode-live-debugger`. Configure `s3LiveDebugger.pythonPath` if `python` is not the right interpreter. The extension locates the S3 root and runs against that checkout; it does not clone or pin a separate compiler.

Create a launch configuration using `type: "s3-live"`, `request: "launch"`, and a `.s3` `program` path in the active workspace. The included configuration launches the current file.

## Capabilities and limitations

- The adapter responds to `initialize` before emitting `initialized`. It prepares the selected file on `launch` but withholds the launch response until `configurationDone`; only then does it answer launch, announce the worker thread, and start execution.
- Source breakpoints are replaced per request for the selected source. A breakpoint is verified only when compiled instruction metadata reports that source line. Function breakpoints are verified against compiled function names.
- Continue, pause, step-in, next, step-out, one dummy thread, and observer-derived call-stack positions are supported. Stack-frame names explicitly say “observer-derived”; these are not native debugger frames.
- Scope lists are empty. Variables, evaluation, assignment, and memory inspection are unsupported because the observer does not expose runtime values. Frame references are invalidated on resume.
- Source size, instruction count, call depth, preparation time, and run time are bounded by adapter limits.

This worker process is an execution/control boundary, not an OS sandbox. Do not use this adapter for untrusted code; source runs with the launching user's operating-system privileges. The adapter accepts only regular `.s3` files within the active workspace and does not provide an arbitrary-source/web execution endpoint, but that path restriction is not a security sandbox.
