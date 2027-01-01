# Kernel and validation methodology

## S3 kernels

src/kernels.s3 is the implementation under test. It does not call the
compiler's pre-existing s3.v1.science library:

- Dot product: sum(left[i] * right[i]); unequal lengths return status 1.
  Empty vectors are valid and produce zero.
- Mean: sum(values) / n; an empty vector returns status 2.
- Population covariance: compute each vector mean, then the centered-product
  sum divided by n (two passes); vectors must be equal-length and nonempty.
  Unequal lengths return status 1; two empty vectors return status 2. The
  `covariance_known_4_3` fixture uses `[1,2,3]` and `[2,4,6]`, whose population
  covariance is exactly 4/3 before binary64 rounding.
- Composite trapezoidal integration: for equally spaced samples y[i] and
  positive spacing h, compute
  sum((y[i] + y[i + 1]) * h / 2) over adjacent pairs. Fewer than two samples
  return status 2; non-positive spacing returns status 3.
- Dense matrix-vector multiplication: the matrix is a row-major flattened
  `f64_vector`, and the input vector length defines the column count. For row
  r, output[r] is the sum over c of matrix[r * columns + c] * vector[c]. The
  matrix and vector must be nonempty, the matrix has at most 128 cells, and
  its cell count must be divisible by the vector length. A malformed shape or
  an out-of-range row selection returns status 1; the whole-product function
  represents an invalid shape by an empty output vector. The 128-cell bound
  keeps row/column indexing and generated fixtures small and bounded.

These are discrete definitions. The trapezoid tests compare against the
discrete rule, not against an unqualified claim about the exact integral of an
arbitrary continuous function.

## Independent oracle and tolerances

The harness computes expected values in Python using math.fsum over products,
values, centered covariance products, independently enumerated adjacent
trapezoids, or the selected row's matrix-vector products. The matrix-vector
oracle independently applies the row-major indexing formula rather than
calling the S3 kernel. It does not call S3 code or use the S3 result to
construct the oracle. Fixtures also contain
expected results; the harness verifies that the oracle agrees with those
fixture values before comparing the compiled program.

All value comparisons use:

    abs(actual - expected) <= max(1e-12, 1e-12 * abs(expected))

The S3 loop accumulates sequentially while the oracle uses compensated
summation, so exact equality would be an inappropriate general contract for
binary64. The tolerance is conservative for the small, bounded fixtures here;
it is not a performance claim or a promise of error bounds for arbitrary
ill-conditioned workloads. Status results require exact integer equality.

## Input contract

The Python boundary accepts only one-dimensional lists or tuples of finite
numbers, rejects booleans, caps each vector at 128 elements, and limits
absolute input values and spacing to 1e100. The cap bounds fixture and
generated-program size; it is not a compiler or language maximum. Public
validators additionally reject unequal dot-product/covariance lengths, empty
means and covariance inputs, integration with fewer than two samples, and
non-positive spacing. Matrix-vector validation rejects empty operands,
non-rectangular flattened shapes, matrices over 128 cells, non-finite values,
and values whose absolute magnitude exceeds 1e100.

The S3 kernels report operation-level shape and domain errors as status values.
IEEE exceptional values are not detected in S3 source because this lab does not
rely on an isfinite primitive; callers must honor
the finite-input precondition. Tests intentionally pass a few finite but
operation-invalid cases directly to the S3 kernel to verify its status codes.

## Reproducibility and execution mode

Every generated S3 program is hashed after joining the checked-in library
source with a deterministic fixture-specific main. The hosted JSON report
records that source SHA-256, the library and fixture SHA-256, the current S3
Git commit, whether the checkout was clean, expected and actual values,
absolute/relative error, status, and process error text. The harness allows a
dirty worktree and verifies that the Git revision and worktree status do not
change during a hosted run.

The CLI prints JSON to stdout unless `--report` is supplied. Raw reports must
be written outside the Git checkout. Native qualification is opt-in and uses
`--native-ssh-target` to reach a Linux x86-64 host. The harness verifies host
architecture, required tools, and a tmpfs `/tmp` with at least 512 MiB free
before staging anything. It transfers a compressed Git archive of the current
committed S3 `HEAD` to a unique remote `/tmp` directory and runs the same
generated programs through `check`, native `build`, ELF header inspection
(`readelf`), and execution. It refuses uncommitted changes under `bootstrap/s3/`
because the remote archive contains committed `HEAD`; other dirty files are
allowed. The remote temporary directory is removed even when the run fails.

The imported native probe uses an integer pass/fail wrapper for numeric cases,
based on the standalone output limits at the source commit. That assumption has
not been requalified against the current native compiler. Native qualification
was not run for this integration: the configured `s3-vm` SSH connection was
refused, and available WSL `/tmp` reports filesystem type `wslfs`, not `tmpfs`.
No native ELF result is claimed.

Status classification is deliberate: `ENVIRONMENT_BLOCKED` is used for SSH,
host architecture, required tools, or tmpfs prerequisites. After those host
prerequisites pass, `BACKEND_UNSUPPORTED` means the current compiler doctor
reports that its native backend is unavailable. A case-specific unsupported
operation is recorded as `NATIVE_CAPABILITY_UNSUPPORTED`; if other cases run,
the suite reports `PARTIAL_UNSUPPORTED` and still executes every fixture it can.
`FAIL` means an otherwise-supported pipeline or numerical predicate failed.
These correctness fixtures do not measure performance or establish scaling.
