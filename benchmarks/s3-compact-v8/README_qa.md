# S3 Compact V8 validation and CI diagnostics

This report is separate from the extraction-profile README in this folder. It
records bounded tests, the renderer investigation, and PR #344's remote checks.
Remote CI and local results are separate; neither is substituted for the other.

## Reproduce the local matrix

Run from WSL at the V8 repository root. The all-scope command captures the
first repository failure, runs every S3 Compact module individually, then
isolates compiler CLI and renderer modules:

```sh
python3 benchmarks/s3-compact-v8/run_local_matrix.py \
  --repo . \
  --revision 16798db296a1bd009d0a1797de6dd907dd32a81a \
  --scope all \
  --output benchmarks/s3-compact-v8/results_local_matrix.json \
  --module-timeout 180 \
  --suite-timeout 180 \
  --memory-limit-mib 4096
```

The stable V1–V7 regression selection (excludes V8 tests still under active
development) is:

```sh
python3 benchmarks/s3-compact-v8/run_local_matrix.py \
  --repo . \
  --revision 16798db296a1bd009d0a1797de6dd907dd32a81a \
  --scope versioned \
  --output benchmarks/s3-compact-v8/results_versioned_matrix.json \
  --module-timeout 180 \
  --suite-timeout 180 \
  --memory-limit-mib 4096
```

The renderer-only selection uses `--scope renderer` and writes
`results_renderer_matrix.json`.

Each pytest module runs sequentially in its own process group with a 4-GiB
`RLIMIT_AS`, 180-second wall limit, and pytest's 45-second faulthandler dump.
The outer timeout terminates that process group, including child subprocesses.
The runner records and compares a pre/post fingerprint of relevant source,
configuration, and selected test inputs; a concurrent edit invalidates the
scope. Python syntax is checked with `compile()` without writing bytecode.
Ruff and pytest-timeout are not installed, and the harness does not install
tools or alter test fixtures.

## V1–V7 regression results

The focused versioned run exited successfully: 13 modules, 114 tests passed,
no failures or timeouts. The pre/post input fingerprint matched. The V8
dictionary and extraction modules were excluded while those changes were
being authored.

| Module | Passed | Time |
|---|---:|---:|
| `test_s3_compact.py` | 10 | 5.57 s |
| `test_s3_compact_v2.py` | 14 | 4.89 s |
| `test_s3_compact_v3.py` | 19 | 3.15 s |
| `test_s3_compact_v4.py` | 6 | 3.80 s |
| `test_s3_compact_v4_cache.py` | 10 | 1.64 s |
| `test_s3_compact_v4_huffman.py` | 2 | 7.44 s |
| `test_s3_compact_v5_hybrid.py` | 7 | 1.64 s |
| `test_s3_compact_v5_solid.py` | 21 | 1.34 s |
| `test_s3_compact_v6_cli.py` | 4 | 1.49 s |
| `test_s3_compact_v6_huffman.py` | 2 | 5.20 s |
| `test_s3_compact_v6_solid.py` | 9 | 5.34 s |
| `test_s3_compact_v7_huffman.py` | 3 | 2.15 s |
| `test_s3_compact_v7_integrity.py` | 7 | 1.65 s |

Python syntax compilation passed for all 10 `s3_compact` Python files. The
clean V3 module result is 19/19 after moving the temporary
`native_shared_dictionary.s3` prototype outside the `native_*.s3` glob. The
earlier overlapping attempt is excluded from baseline and recorded only as
[`TRANSIENT_SOURCE_COLLISION`](results_transient_source_collision.json); its
V3 traceback is kept under
[`logs/transient-source-collision/`](logs/transient-source-collision/).

Machine-readable per-module commands, counts, times, limits, and fingerprint
are in [`results_versioned_matrix.json`](results_versioned_matrix.json).

## Full repository first failure

The first-failure diagnostic collected 5,411 tests and stopped after 91 passes
at `tests/test_assembly_program_text_adapter.py::test_render_supported_program_matches_first_fixture_outputs` (5.89 s). The assertion
compares generated LF bytes with a raw CRLF fixture; byte 12 differs. Windows
Git reports `core.autocrlf=true`, and `git ls-files --eol` reports `i/lf w/crlf`
for the fixture with no `.gitattributes` eol rule. This is a checkout line
ending issue in a renderer adapter fixture. No fixture was modified, and all
tests after the first failure remain unrun. The full suite is not marked PASS.

The command was `python3 -m pytest -x -vv -o addopts= --tb=long`; its log is
[`logs/full_repository_first_failure.log`](logs/full_repository_first_failure.log),
with summary and environment in
[`results_full_suite_first_failure.json`](results_full_suite_first_failure.json).

## Renderer-only diagnosis

The first renderer run used the 180-second module cap while extraction code was
still being edited. Its fingerprint detected that concurrent mutation, so that
result remains only as a diagnostic in
[`results_renderer_matrix.json`](results_renderer_matrix.json).

The final run used stable source and a matching pre/post fingerprint, with a
60-second module cap. `test_assembly_program_render.py` passed 3/3 in 0.96 s.
The adapter, renderer-readiness, and compare modules each reached their 60-second
limit. The captured stack dumps show their test subprocesses blocked in
`subprocess.run().communicate()`. The adapter output also contains failure
markers before the timeout but no final pytest summary, so those cases remain
unclassified; the first full-suite failure is independently traced to the
CRLF/LF fixture mismatch described above. See
[`results_renderer_matrix_final.json`](results_renderer_matrix_final.json) and
its module logs.

## V8 targeted regression results

After extraction and dictionary work stabilized, an additional focused pytest
run passed 58 tests across the V8 dictionary, V8 extraction profiling, exact
serial instruction-budget semantics, S3SOLID V2, and S3SOLID V3 integrity
modules. The separate versioned matrix above passed 114 tests across V1–V7.
The complete repository suite remains incomplete; these focused results do not
replace it.

## Environment

The tested WSL environment was Python 3.12.3, pytest 7.4.4, Linux
4.4.0-26100-Microsoft, x86-64. The project optional development dependency
specifies pytest 8 or newer. Ruff and `pytest-timeout` are unavailable; pytest's
built-in `faulthandler_timeout` plus the external process-group timeout were
used. The harness caps each child at 4 GiB and each module at 180 seconds. WSL
did not expose cgroup `memory.max`; WSL Git cannot resolve this checkout's
Windows `.git` pointer, so Git configuration and line-ending data were read
with Windows Git.

## GitHub Actions

The source PR [#344](https://github.com/SamDevlab/s3-language/pull/344) is open and
reported mergeable at the observed V7 head. The V8 delivery PR
[#345](https://github.com/SamDevlab/s3-language/pull/345) targets `feat/s3-compact-v7`
at the committed V8 head. Both PRs have 14 workflow jobs with empty step lists.
Diagnostics for representative unit, renderer, native-x86-64, package-gate,
and security-gate checks carry this annotation:

> The job was not started because recent account payments have failed or your
> spending limit needs to be increased. Please check the 'Billing & plans'
> section in your settings

Classify both remote statuses as `BLOCKED_BY_BILLING` / `JOB_NOT_STARTED`, with
no remote test results. V8 PR checks therefore leave its merge state unstable.
No rerun or billing/policy bypass was attempted. See
[`results_github_actions.json`](results_github_actions.json).
