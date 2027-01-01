# S3 Science lab

This lab contains five small numerical kernels written in S3 and a Python
harness that checks them against independent oracles: dot product, mean,
population covariance, composite trapezoidal integration, and bounded dense
matrix-vector multiplication. These correctness fixtures make no performance,
scaling, or ternary-representation claim.

## Provenance and scope

- Source repository: `SamDevlab/S3-Science`
- Source branch: `codex/v4-science-numerics`
- Source commit: `b83dc7a8ebd3d7a22006c2ac8b406a452dc4e913`
- Imported: `src/kernels.s3`, the `s3science` hosted harness, the optional
  native qualification runner, fixtures, tests, methodology, and lab contract.
- Excluded: generated JSON reports under the source repository's `reports/`.

The S3 checkout at the T8 base (`c933db005f6d2961512678a90d4fd72351428146`)
did not contain `labs/science/`. Existing scientific examples and tools remain
in their current locations; this lab adds the separately sourced kernels and
oracle rather than claiming those files were moved.

The harness uses `labs._shared.compiler.compiler_root()` to locate this S3
checkout. It records the current Git commit and whether the worktree is clean;
a dirty checkout is allowed. It does not require an old compiler SHA, an
external checkout, or `S3_COMPILER_ROOT`.

## Run

From the repository root:

```powershell
py -3.11 tools/check.py labs --lab science
py -3.11 -m pytest tests/test_layering.py -q
py -3.11 -m labs.science.s3science.harness
```

The CLI prints the JSON result to stdout by default. To save raw evidence, pass
an explicit path outside the Git checkout:

```powershell
py -3.11 -m labs.science.s3science.harness --report ..\science-report.json
```

The test suite can also be run from `labs/science/` with
`py -3.11 -m unittest discover -s tests -v`.

## Native qualification

Native ELF qualification is opt-in and needs a reachable Linux x86-64 SSH host
with GCC, assembler, linker, `readelf`, Python, and at least 512 MiB free on a
`/tmp` tmpfs. To request it, add `--native-ssh-target <host>` and optionally
`--native-report <path-outside-the-checkout>`.

Native qualification was not run for this integration: the configured
`s3-vm` SSH connection was refused, and the available WSL `/tmp` reports the
filesystem type `wslfs`, not `tmpfs`. No native ELF result is claimed. The remote runner archives the
current committed S3 `HEAD` and refuses uncommitted edits under `bootstrap/s3/`;
other dirty worktree files do not prevent the hosted checks.

The harness validates finite inputs, caps vectors at 128 entries and matrices
at 128 cells, and compares numeric results using
`abs(error) <= max(1e-12, 1e-12 * abs(expected))`. See
[`docs/methodology.md`](docs/methodology.md) for formulas and limitations.
