# S3 Developer Platform lab

**Status:** experimental lab; no Marketplace publication or public deployment.
**Owner:** S3 repository maintainers.
**Hypothesis:** local trace, debugging, package-inspection, and Playground tools can use the current S3 compiler without placing platform code in `bootstrap/s3`.

## Provenance and scope

Imported from `SamDevlab/S3-DevPlatform`, branch `codex/v4-r2-trace-debugger`, commit `42adf8d9d97e5b941f0c6584cbfafa9f6f0178de`.
The import includes hosted trace/DAP tools, the signed offline Package Hub, the loopback-only Playground, hosted live debugging, and local VS Code trace integrations. The S3-T1 emulator debugger and RTL waveform viewer were excluded with their tests and schemas. Existing LSP modules from the earlier S3 core/labs split remain in this directory.

Runtime compiler access goes through `labs._shared.compiler.compiler_root()` and records the current S3 `HEAD`; it does not clone or require a separate fixed compiler checkout. Initial source-repository capability and native-smoke documents describe historical evidence and do not qualify the current compiler revision.

## Run

From the S3 repository root:

```powershell
py -3.11 tools/check.py labs --lab devplatform
py -3.11 -m labs.devplatform.s3devplatform.cli compiler info
py -3.11 -m labs.devplatform.s3devplatform.cli playground
```

The Package Hub uses the optional `devplatform` extra for `cryptography>=43`; install it in the selected Python environment with `py -3.11 -m pip install -e ".[devplatform]"` when signed-registry support is needed. The core dependency list remains empty.

The Playground is analysis-first and loopback-only. Its curated run path executes an allowlisted example from the current checkout under the launching user's permissions; it is not an OS sandbox. Use only trusted checkout content.
