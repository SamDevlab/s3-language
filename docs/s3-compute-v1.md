# S3 Compute V1

S3 Compute V1 is an experimental, process-local runtime for repeating one
bounded numeric kernel without recompiling or starting a subprocess per call.
The first workload is a complete generation of Conway's Game of Life. The same
S3 source also provides HighLife (B36/S23).

```text
S3 source -> CompilationCache -> native shared object -> loaded KernelHandle
                                                    -> repeated input/output calls
```

`S3ComputeRuntime` defaults to an explicit native backend. Use
`S3ComputeRuntime(backend="hosted")` to run the same exported S3 function with
the existing IR interpreter. A native preparation error is returned to the
caller; it never silently selects the hosted path.

## Example

```python
from array import array
from pathlib import Path

from bootstrap.s3 import S3ComputeRuntime

source = Path("examples/compute/conway.s3").read_text(encoding="utf-8")
with S3ComputeRuntime(backend="native", optimization="O1") as runtime:
    with runtime.prepare_kernel(source, "conway_step") as kernel:
        current = array("q", [0] * (64 * 40))
        next_state = array("q", [0] * (64 * 40))
        result = kernel.execute(current, 64, 40, next_state)
```

An application keeps both arrays and swaps them after a successful call. Each
`execute` call processes the entire grid and records backend, call count,
elapsed time, logical input/output bytes, and copied bytes. `KernelHandle.close`
unloads its library and removes the temporary build directory. Calls on the
same handle are serialized; closing it waits for an active call. Closing the
runtime closes its active handles.

## V1 buffer contract

The supported function shape is:

```text
export fn step(current: &[i64], width: i64, height: i64,
               next: &mut [i64]) -> i64
```

The existing native FFI lowers each slice to a pointer and an explicit length.
The runtime validates the exported IR signature, dimensions, multiplication
overflow, exact input length, output capacity, and non-overlapping buffers
before calling native code. It accepts caller-owned, contiguous signed 64-bit
`array('q')` buffers and holds Python buffer views for the duration of a call,
which prevents resizing while native code is using the storage. S3 source sees
the checked slice contract, never an integer pointer.

For these arrays, native execution passes the caller's storage directly and
reports `copied_bytes=0`; this does not claim zero-copy for other Python buffer
types. The caller must not mutate either array concurrently with `execute`.
For the cellular kernels, callers provide only values encoded as `0` or `1`;
the example adapter validates initial and reset states before execution.
V1 permits up to 16,777,216 cells by default; a runtime can choose a lower bound
with `max_cells`.

The existing Python buffer ABI is designed for byte views. V1 uses the native
backend's already-supported numeric slice ABI for i64 grids, and keeps its
pointer and length contained at the Python/FFI call boundary. The hosted mode
copies slice values into interpreter cells and copies mutable output values
back; its results are explicitly labeled `hosted`.

Native calls reset the configured instruction budget for each invocation. A
checked native runtime failure unwinds to Python as `KernelTrapError`; a kernel
that returns a nonzero status raises `KernelExecutionError`. A failed native
call may have partially written the output buffer. The caller owns both buffers
and must keep them exclusively borrowed until `execute` returns; separate
handles do not coordinate access to shared arrays.

`CompilationCache` caches source compilation by its existing source, syntax,
optimization, IR, and Assembly identities. A `KernelHandle` keeps one loaded
native artifact for repeated execution. Preparing another handle for the same
source reuses the cached compiler result but builds and loads its own shared
object; V1 does not persist or reuse native artifacts across handles.

## Conway and HighLife rules

Cells are encoded as `0` (dead) and `1` (alive). The edges are finite: neighbors
outside the grid are dead and there is no wrap. This edge choice is the V1
contract because the original Cellular Lab source is unavailable in this
checkout; it is not attributed to that application. `conway_step` uses B3/S23.
`highlife_step` uses B36/S23. Both kernels read `current` and write `next`, so
each generation observes the complete previous generation.

The runtime package does not include a GUI. The small example adapter in
`examples/compute/cellular_lab_adapter.py` owns the two arrays, prepares once,
supports Conway and HighLife, and returns a detached snapshot for rendering.
The supplied Cellular Lab UI was not present in this workspace:

```text
CELLULAR_LAB_UI_INTEGRATION=BLOCKED_SOURCE_UNAVAILABLE
```

When that source is available, initialize one runtime and adapter when the
automaton is selected, call `step()` from the existing generation timer, and
render `snapshot()` after the kernel returns. Keep rendering outside the
kernel timing interval and retain the application's other rule implementations
as its own integration decision.

## Cloud preparation and validation

Run `tools/prepare_compute_cloud.sh` in a Linux x86-64 checkout. It creates or
updates only the repository's `.venv`, installs `.[dev]`, checks the existing
GCC/binutils/Git toolchain, verifies the S3 CLI and performs a native one-cell
kernel smoke. It does not change global Cloud settings. Python 3.11+, GCC,
Binutils, and Git are required; `perf` is optional.

Targeted runtime tests:

```sh
.venv/bin/pytest tests/test_compute_runtime.py tests/test_ffi_capability.py \
  tests/test_m147_python_buffer_abi.py -q
```

The performance harness is `tools/benchmark_compute_cloud.py`. It separates
process/package startup, compiler pipeline timings, FFI code generation,
assembler/linker timings, library loading, buffer setup, native call time,
host-call count, logical bytes, copies, and peak RSS. Hosted results are limited
to the 16x16 workload to keep the initial diagnostic bounded; native results
cover 16x16, 64x40, 128x80, and 256x160. It uses warmups and repeated samples
and records median, minimum, maximum, and standard deviation. Results are
specific to the recorded host and are not directly comparable with the
historical Windows measurements.

The recorded benchmark uses an explicit 500,000,000-instruction ceiling per
native call. A later targeted one-generation check of the same 256x160 seeded
grid passed with both the runtime default of 100,000,000 and the explicit
500,000,000 ceiling. The runtime default remains 100,000,000; the benchmark
override is retained so its recorded configuration stays explicit.
