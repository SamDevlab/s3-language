# S3 Compute V3: standalone native packages

V3 adds a build-time packager and a small Linux x86-64 executable loader for
the S3 Compute V1 grid ABI. The stable Python compiler and GCC are used only
when building packages. The packaged S3 kernel and loader execute on a target
without Python, GCC, an assembler, or a linker.

## Build packages

From the repository root, build packages for the five kernels already in the
Toolkit V2:

```sh
.venv/bin/python tools/build_compute_packages.py --output /tmp/s3-compute-v3
```

The build uses `S3ComputeRuntime` and its existing `CompilationCache`. Each
package directory contains `kernel.so`, `s3-loader`, `manifest.s3`, and
`README.txt`; a `.tar.gz` archive is created alongside it. Existing package
paths are never overwritten. Use a fresh output directory for a new build.

The S3 computation remains in the original `.s3` kernel sources. C is used for
the loader, buffer allocation, integrity checks, dispatch, timing, and cleanup.
The loader uses the existing V1.2 FFI entry point and ABI:

```text
(current: &[i64], width: i64, height: i64, next: &mut [i64]) -> i64
```

The native wrapper accepts the corresponding C ABI pointer/length arguments,
resets the compiled S3 instruction budget on each call, and provides the
checked-trap recovery boundary already used by V1.2.

## Run on a target

Extract a package on the target and invoke the executable directly:

```sh
tar -xzf conway.tar.gz
./conway/s3-loader ./conway 64 40 20
```

Rule 30 and Rule 110 are one-dimensional and require `HEIGHT=1`. Their input
line gets one zero-valued halo cell at each end, matching Toolkit V2. Other
kernels receive the logical grid directly. The loader writes a deterministic
initial state and reports the final state SHA-256 so results can be compared
with Toolkit V2.

Build-time tools are not required by the loader. A target needs Linux x86-64,
glibc and its dynamic loader, `dlopen`, and the `/proc/self/exe`,
`/proc/self/fd`, and `/proc/self/statm` interfaces. The S3 kernel library is
checked with `readelf` at build time and must have no `DT_NEEDED` entries. The loader itself depends on
the target system's C runtime; its required shared libraries are reported by
`ldd` on the build host.

## Package and runtime checks

The strict line-oriented manifest records the package format, S3 ABI, wrapper
ABI, architecture, kernel name and symbols, instruction and cell limits, halo
size, S3 source hash, and hashes for the library and loader. Before calling
the kernel, the loader checks the manifest, architecture, symbol presence,
buffer dimensions and limits, and both binary hashes. It then allocates two
`i64` buffers, invokes the kernel for each requested generation, swaps buffers,
checks the status and trap flag, hashes the final logical state, and releases
the library and buffers.

The default per-call instruction budget is the existing Compute V1 value of
100,000,000 instructions. The package builder rejects a higher configured
value. The existing cell ceiling remains 16,777,216. The loader also limits a
single invocation to 1,000,000 generations. These limits do not make a kernel
or package a sandbox.

The loader samples its current resident pages from `/proc/self/statm` after
execution while the kernel and buffers are still live. This is a point-in-time
resident-memory reading, not a peak-memory reading.

The checked-trap wrapper recovers S3 runtime checks such as bounds and
instruction-budget traps by restoring its saved stack/frame state and callee
saved registers. It cannot recover from segmentation faults, arbitrary native
code, process termination, or resource exhaustion. Only execute packages
built from trusted S3 source. The manifest hashes detect file changes relative
to the manifest; because the package is unsigned, those hashes do not
authenticate its publisher.

Package format v2 also records the optimization level, instruction-budget mode,
and selective HP cost-model setting used to build the kernel. The builder keeps
`per-instruction` as its default. Experimental modes require an explicit
`--instruction-budget-mode` choice, for example:

```sh
.venv/bin/python tools/build_compute_packages.py --output /tmp/s3-cyclic-hybrid --kernels cyclic_ternary --instruction-budget-mode loop-hybrid
```

The loader and host API continue to accept v1 manifests. Because v1 did not
record these compiler settings, it does not infer them from the package. A v2
manifest must contain all build-mode fields, and the loader rejects unsupported
values.

## Validation and measurement

The targeted test module builds and extracts all five packages, runs their
loaders with a restricted `PATH`, compares state hashes with Toolkit V2, and
checks tampering, architecture rejection, bounds, trap handling, and kernel
library dependencies:

```sh
.venv/bin/python -m pytest tests/test_compute_standalone.py -q
```

The Cloud validation also ran all five packages in an isolated `bubblewrap`
root filesystem containing only the package, glibc's `libc.so.6`, its dynamic
loader, `/proc`, and `/dev`. The root had no `/usr` or `/opt`, and the process
environment used `PATH=/no-tools`; Python and the compiler toolchain were not
present in that runtime root.

For same-host measurements, compare one package against Toolkit V2 with the
same state, dimensions, and generation count:

```sh
.venv/bin/python tools/benchmark_compute_v3.py \
  --packages /tmp/s3-compute-v3 --kernel conway \
  --samples 5 --warmups 1 --output reports/s3-compute-v3/conway-benchmark.json
```

The standalone row separates process wall time, main setup, package
verification, library loading, kernel time per generation, and resident bytes. The
Toolkit row includes preparation costs and per-generation elapsed/kernel
times. The harness requires identical final state hashes. Timings from
different hosts are not directly comparable.

## Limitations

- The package format targets Linux x86-64 with glibc; it is not a portable
  cross-platform binary format.
- There is no signature or publisher identity, package manager, dynamic plugin
  discovery, or sandbox.
- The CLI demonstration seeds the grid internally; it is an executable proof
  of the loader/ABI path, not a replacement for Cellular Lab's input and UI
  integration.
- Package creation still requires the stable S3 Python compiler and native
  build tools on the build machine.
