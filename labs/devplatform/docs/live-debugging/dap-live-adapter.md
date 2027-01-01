# Hosted live adapter

The VS Code `s3-live` adapter is implemented separately from the postmortem trace adapter. It compiles a selected workspace `.s3` file in a spawned worker and controls real IR execution at the current checkout's synchronous pre-instruction callback. The callback reports instruction positions and function entry/return; it does not expose live variable values.

## DAP lifecycle

The adapter follows the [official DAP overview](https://microsoft.github.io/debug-adapter-protocol/overview): it responds to `initialize` before sending `initialized`; accepts `launch` and prepares the worker without answering launch yet; accepts breakpoint requests; then responds to `configurationDone` before sending the deferred launch response and starting execution. It announces one dummy thread, emits `stopped` with thread ID 1, and emits thread-exited and `terminated` events when the worker ends. A worker that exits without a terminal IPC message is reported as a crash by the live-session layer.

Each `setBreakpoints` request replaces the set for the requested source. The active program's lines are verified only if compiled instructions carry matching source metadata; requests for another source receive unverified statuses and do not alter the active program's breakpoints. Function breakpoint verification is based on compiled function names. Continue and stepping emit `continued`; stack/variable references are invalidated on resume. Stack-frame names are explicitly marked “observer-derived.”

Scopes are empty. Variable evaluation, assignment, and memory inspection return explicit unsupported responses: the observer provides neither values nor native frame handles. These are limitations, not empty values inferred from a debugger snapshot.

## Boundaries

Launch accepts only regular `.s3` files whose resolved path is within the active VS Code workspace. Source bytes, instruction progress, call depth, preparation time, and run time have limits. The workspace check is a user-interface boundary, not an operating-system security boundary. The spawned process is not a sandbox: programs execute with the launching user's privileges. Only run trusted local source. There is no arbitrary-source or web execution endpoint.

The current S3 checkout supplies the compiler modules. No compiler, emulator, or runtime files are patched, and no monkeypatching is used. The existing private synchronous observer remains the execution hook; its use is isolated in the worker and tested against the current checkout.
