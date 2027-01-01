# S3 Compute V5: scientific stencil kernel

V5 adds the `stencil5point` kernel as a numeric workload over the existing S3
Compute V1 grid ABI. The arithmetic kernel is written in S3 and uses the
existing persistent runtime, Toolkit, standalone package format and C host API.

## Numerical contract

The logical state is a row-major matrix of signed `i64` values, restricted by
the kernel descriptor and package manifest to `0..255`. For each cell, the
kernel adds the center and its north, south, east and west neighbors. Neighbors
outside the finite matrix contribute zero. The next value is
`(sum + 2) / 5`, using integer division toward zero. With nonnegative values
this rounds the mean to nearest; an exact half cannot occur for a denominator
of five. The input range bounds the largest numerator to `1277`, avoiding
overflow.

The host places the logical matrix inside a one-cell zero halo on all sides.
The S3 kernel processes that physical matrix, writes zero into the outer halo,
and computes every logical cell from its five samples. Toolkit snapshots and
the C API copy operation strip the halo. Buffers are reused across generations.
This is a deterministic stencil workload; it is not presented as a validated
physical model.

## Toolkit use

```python
from examples.compute.scientific_kernel_toolkit import create_scientific_toolkit

with create_scientific_toolkit(backend="native") as toolkit:
    state = [0] * (64 * 40)
    kernel = toolkit.prepare("stencil5point", 64, 40, state)
    next_state = kernel.run(10)
```

`KernelDefinition.value_domain` accepts an inclusive `ValueDomain(minimum,
maximum)`. Existing `valid_states` tuples remain supported and continue to
validate the five cellular automata. Dimensions, multiplication overflow,
physical halo size, buffer lengths, and the existing cell/instruction limits
are checked by the Toolkit and runtime.

## Standalone package and C host API

Build the native package in the build environment:

```sh
python tools/build_compute_packages.py \
  --output build/scientific \
  --kernels stencil5point
```

The package manifest records the domain and row/column halo alongside the
existing ABI, architecture, hashes, cell limit and instruction limit. Old V3
manifests without the new optional fields continue to default to the original
binary or ternary domains and their original halo behavior.

### Experimental inline stencil variant

The standard `stencil5point.s3` source and `per-instruction` package default
remain unchanged. An opt-in source variant inlines the pure five-sample helper
at the hot call site. The variant supports the default `per-instruction` mode
and the explicitly experimental `loop-hybrid` accounting mode:

```sh
python tools/build_compute_packages.py \
  --output build/stencil-inline-default \
  --kernels stencil5point \
  --inline-stencil-helper
```

Choose `loop-hybrid` explicitly to use the faster experimental accounting
mode:

```sh
python tools/build_compute_packages.py \
  --output build/stencil-inline \
  --kernels stencil5point \
  --instruction-budget-mode loop-hybrid \
  --inline-stencil-helper
```

The builder rejects this variant for other kernels and the unqualified
`exact-segment` mode. With the standard 100,000,000-instruction limit, the
final inline source passed the C oracle on all three target grids. The size
probe found inline traps at 1248×1248 in both accounting modes while the helper
source passes; both sources trap at the tested 1280×1280, 1536×1536 and
2048×2048 grids. To fail before execution, inline packages cap `max_cells` at
1,483,524, the physical cell count for a 1216×1216 logical stencil plus halo.
The probe used one host and did not exhaustively test rectangular shapes. A
later single-run boundary sample passed the C oracle on 11 in-cap rectangular
or square shapes in `loop-hybrid` and four of those shapes in
`per-instruction`, including a 16×82,416 logical grid at the exact physical-cell
cap. This sample is not a cross-host or performance qualification. In a paired
18-sample-per-grid comparison, inline reduced direct kernel time by
9.6–10.4% in `per-instruction` and 40.2–45.5% in `loop-hybrid`. The candidate
remains experimental: one WSL2 host, no CPU pinning, and about 11.6–12.4× the C
`-O2` kernel time in the default mode.
See the [M2 inline qualification report](integration/20261125/S3-verified-compute-M2-stencil-inline.md)
for the full protocol, source hashes, confidence intervals, and decision.

Build `libs3compute_host.so` in the build environment with
`python tools/build_compute_host_api.py`. A C application opens a trusted
package with `s3_compute_session_open`, submits caller-owned `i64` arrays with
`s3_compute_session_reset`, invokes repeated generations with
`s3_compute_session_run`, and copies the logical result with
`s3_compute_session_copy_state`. Input arrays are borrowed only until reset
returns. Output arrays remain caller-owned. The session owns its internal
buffers and loaded library; no internal pointers are exposed. Sessions remain
single-threaded. Close the session with `s3_compute_session_close`.

The runnable example `examples/compute/scientific_host_demo.c` reads two
deterministic states created by the host application, runs ten generations for
each using one session, checks both results against the independent C reference,
and writes the two output states as native little-endian `i64` values.

## Validation and benchmark

Run the focused Cloud tests with:

```sh
python -m pytest tests/test_compute_scientific.py -q
```

Run the same-host measurement with:

```sh
python tools/benchmark_compute_scientific.py
```

The benchmark uses 64×40, 128×80 and 256×160 matrices, one warmup and five
alternating samples by default. It records S3 compilation/preparation, package
creation, session opening, package verification, library loading, input/output
copy time, per-generation kernel time, end-to-end API time, C reference time,
memory and artifact sizes. The C reference uses GCC `-O2`; its run includes
input and output copies and reuses two state buffers. Reports are written to
`reports/s3-compute-v5/scientific-stencil-benchmark.md` and `.json`. Results
are same-host workload measurements and do not imply general performance
superiority.

## Performance research status

The original V5 baseline was about 52–68 times slower than the `-O2` C
reference. Follow-up investigations now separate the accounting mode, direct
kernel, output validation, and host API. The inline candidate reduces the gap
to roughly 11.6–12.5× with default `per-instruction` accounting and 5.5–5.9×
with `loop-hybrid` on the tested stencil grids. Neither result justifies
changing the default or making a general performance claim.
The M2 report links the same-host evidence and documents the remaining work.

## Trust and runtime limits

Native package hashes detect changes relative to the manifest; they do not
authenticate who produced a package. Load only packages built from trusted S3
source. The loader and C API are not sandboxes for untrusted native code. The
existing default limit of 100,000,000 S3 instructions per invocation is
preserved. The target machine needs Linux x86-64, glibc, a system dynamic
loader, and `/proc`; Python, GCC, an assembler and a linker are build-time
requirements only.
