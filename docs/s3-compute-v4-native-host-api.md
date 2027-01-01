# S3 Compute V4: native host API

V4 makes the V3 native packages callable from an existing C process. The API
is compiled from the V3 loader translation unit and uses its manifest parser,
SHA-256 checks, Linux ABI declarations, and checked S3 entry contract. Each
open session loads one trusted kernel library and keeps it loaded across
repeated calls. The kernel computations remain compiled S3.

## Build and link

Build the host API on the build machine:

```sh
python tools/build_compute_host_api.py \
  --output build/s3/libs3compute_host.so
```

Applications include `bootstrap/s3/compute_host.h` and link the native library:

```sh
gcc -O2 -Ibootstrap/s3 app.c -Lbuild/s3 -ls3compute_host \
  -Wl,-rpath,'$ORIGIN' -o app
```

Ship the host executable, `libs3compute_host.so`, and one or more extracted V3
package directories. The destination needs Linux x86-64, glibc, `dlopen`,
`/proc/self/fd`, and `/proc/self/statm` for the resident-memory metric. Python,
GCC, Binutils, and the S3 compiler are build-time tools only.

## Session contract

The public API is C ABI version 1. A host explicitly selects a package kernel
and grid dimensions with `s3_compute_session_open()`. Open validates the V3
manifest, ABI, architecture, supported kernel name, shape, limits, packaged
loader hash, kernel-library hash, and exported symbols before loading the
library.

The opaque session owns its library handle and two reusable `i64` buffers.
`s3_compute_session_reset()` borrows the host input only for that call, checks
its element count and state domain, and copies it into the session buffers.
The session retains no pointer to caller memory. `s3_compute_session_run()`
executes the requested generations in the same process without recompiling,
starting a subprocess, or reloading the library. `s3_compute_session_copy_state()`
copies the logical result into caller-owned storage and reports the element
count. Rule 30 and Rule 110 accept a logical line at height 1; the API supplies
their zero halo internally and does not expose the halo in copied output.

Input values are `0` or `1` for Conway, HighLife, Rule 30, and Rule 110; the
cyclic ternary kernel accepts `0`, `1`, or `2`. The API checks kernel output
values before swapping buffers. Dimensions and the internal halo are checked
against the package cell limit and i64 overflow. Package instruction limits
remain capped at 100,000,000 instructions per kernel invocation; a run call is
capped at 1,000,000 generations.

The host owns input and output arrays. It must keep them valid for the duration
of the respective call and must not overlap `written` with the output array.
No pointer into session memory is returned. A session is single-threaded and
not safe for concurrent calls. `s3_compute_session_close(&session)` releases
both buffers, open file descriptors, and the library, and sets the caller's
handle to null. Close on a null handle is idempotent; callers must not use a
session after close.

The API reports session totals and the most recent call's input-copy, kernel,
and output-copy times, along with open, package verification, library loading,
generation, byte-count, and current resident-memory metrics. Resident bytes
are a point-in-time `/proc/self/statm` reading. The benchmark report does not
claim peak RSS because process high-water readings varied with the launcher
parent in this Cloud environment.

## Example

The host demonstration creates the input arrays itself, runs ten generations,
copies the result, resets the session to a different host-created state, runs
ten more generations, copies again, and closes the session:

```sh
python tools/build_compute_host_api.py --output build/s3/libs3compute_host.so
gcc -O2 -Ibootstrap/s3 examples/compute/native_host_demo.c \
  -Lbuild/s3 -ls3compute_host -Wl,-rpath,'$ORIGIN' \
  -o build/s3/native-host-demo
build/s3/native-host-demo /path/to/conway conway 64 40
build/s3/native-host-demo /path/to/rule110 rule110 256 1
```

The example is also run against all five V3 packages in tests and a minimal
root filesystem. Expected results are compared with Toolkit V2 using the same
two inputs and generation counts.

## Measurements

Build the host demo, API library, and V3 sample packages, then compare a
single-state workload on the same machine:

```sh
python tools/benchmark_compute_host_api.py \
  --host-demo build/s3/native-host-demo \
  --api-library build/s3/libs3compute_host.so \
  --kernel conway --width 64 --height 40 --generations 20 \
  --samples 5 --warmups 1 \
  --output reports/s3-compute-v4/conway-benchmark.json
```

The harness requires identical final state hashes and records process wall
time, session open, package verification, library loading, input and output
copy times and byte counts, kernel time per generation, point-in-time resident
bytes, and binary sizes. The harness does not claim peak RSS. V3 seeds
internally; the V4 host submits the equivalent state. Measurements include
small-sample and process-output costs and do not establish a general speedup.

## Trust boundary

Native packages execute machine code in the host process. Only load packages
built from trusted S3 source. Manifest hashes detect changes relative to the
manifest; the packages are unsigned, so those hashes do not identify or
authenticate a publisher. The host API preserves the V1.2 checked-trap boundary
for S3 runtime checks, but it is not a sandbox and cannot recover from arbitrary
native faults, process termination, or resource exhaustion.
