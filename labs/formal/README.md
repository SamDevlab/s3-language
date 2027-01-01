# Formal conformance lab

This lab keeps an independent finite-domain model of the six-trit S3 tryte and checks the public `bootstrap.s3.ternary` API in the current S3 checkout.

## Provenance

- Source repository: `SamDevlab/S3-FormalLab`
- Source branch: `codex/v4-control-properties`
- Source commit: `88fed86fa3bbb550262244c8f94b7c01c457f903`
- Imported scope: independent tryte model, model properties, solver adapter, JSON report schema, and current-compiler API conformance.
- Excluded scope: S3-TISA/CPU tests, RTL/HDL harnesses and their test suites, and generated historical reports.

Conformance uses `labs._shared.compiler.compiler_root()` to find this S3 checkout. It records the current Git revision and the SHA-256 of `bootstrap/s3/ternary.py`, then verifies that the revision and source file stayed unchanged during the run. A dirty worktree is allowed; no historical compiler SHA or external checkout path is required.

## Run

From the S3 repository root:

```powershell
py -3.11 tools/check.py labs --lab formal
py -3.11 -m pytest tests/test_layering.py -q
py -3.11 -m labs.formal.formal_lab run
```

The CLI can also omit compiler conformance when only the mathematical model is needed, or reproduce a specific property:

```powershell
py -3.11 -m labs.formal.formal_lab run --no-conformance
py -3.11 -m labs.formal.formal_lab reproduce --property tryte.invert_involution --inputs 364
```

Z3 is optional. Without the `formal` extra, the report says `SOLVER_UNAVAILABLE`; it does not label an unexecuted query as a proof. Install the extra from the repository root with `py -3.11 -m pip install -e ".[formal]"`.

Reports can contain large/raw evidence. Write them outside the Git checkout when running campaigns. This lab does not claim a proof of the full language, CPU ISA, RTL, physical hardware, or general compiler correctness.
