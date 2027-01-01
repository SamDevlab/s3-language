# S3 Compute V2: lightweight cellular toolkit

V2 adds a small kernel registry and managed double buffers on top of
`S3ComputeRuntime` and `KernelHandle`. It does not replace the compiler cache,
FFI, trap recovery, or native execution path from V1. A `KernelDefinition`
declares the S3 source, exported symbol, accepted state values, optional fixed
height, and optional line halo. `S3ComputeToolkit.prepare(name, width, height,
state)` explicitly selects and prepares one registered kernel. Repeating
`prepare` for the same name and dimensions returns the same prepared object;
`resize` changes buffer dimensions without recompiling.

```python
from examples.compute.cellular_automata_toolkit import create_cellular_toolkit

with create_cellular_toolkit(backend="native") as toolkit:
    kernel = toolkit.prepare("rule30", 256, 1, [0] * 256)
    result = kernel.step()      # one S3 call for one whole generation
    state = kernel.snapshot()   # detached array('q') copy for rendering
```

The toolkit owns two private `array('q')` buffers per prepared kernel and
swaps them after successful calls. `step()` returns the V1
`KernelExecutionResult`; `preparation`, cumulative `metrics`, `last_execution`,
`last_error`, and `buffer_bytes` expose timings, errors, and managed memory.
`reset` and `snapshot` are explicit copy boundaries. No per-cell host calls or
replacement state arrays per generation occur. Input values and dimensions are
validated before preparation or reset. Existing V1 `ComputeError` subclasses
remain the execution errors. Closing a prepared kernel is idempotent; closing
the toolkit closes its prepared kernels and closes the runtime only when the
toolkit created it.

## Registered automata

| Name | S3 symbol | Shape | States | Rule and boundary |
|---|---|---:|---:|---|
| `conway` | `conway_step` | 2D | 0, 1 | Existing Conway B3/S23 and finite dead boundary |
| `highlife` | `highlife_step` | 2D | 0, 1 | Existing HighLife B36/S23 and finite dead boundary |
| `rule30` | `rule30_step` | 1D | 0, 1 | Wolfram Rule 30, finite zero boundary |
| `rule110` | `rule110_step` | 1D | 0, 1 | Wolfram Rule 110, finite zero boundary |
| `cyclic_ternary` | `cyclic_ternary_step` | 2D | 0, 1, 2 | Moore radius 1, excluding the cell; change `s` to `(s+1) mod 3` if at least one neighbor has that target state; finite edge |

Rule 30 and Rule 110 use the conventional neighborhood order `111` through
`000`. The S3 line kernels receive a line padded with one zero-valued cell at
both ends. The toolkit creates and retains those halos in its two buffers,
executes the whole padded line in one i64-slice ABI call, and returns only the
logical line in `snapshot()`. The original Cellular Lab source is unavailable;
the ternary transition and finite boundary are this V2 contract and are not
attributed to the original application.

The public runtime ABI remains the V1 signature
`(current: &[i64], width: i64, height: i64, next: &mut [i64]) -> i64`. The
toolkit does not expose raw pointers and preserves the runtime's size, overflow,
aliasing, instruction-budget, and trap checks. Caller-owned buffers remain
exclusive during a direct `KernelHandle.execute`; toolkit callers instead use
its private buffers and detached snapshots.

## Cellular Lab integration

The V1 `CellularLabAdapter` remains unchanged. `create_cellular_toolkit()` adds
an integration path for all five rules: register once when the application
starts, call `prepare` with the explicitly selected rule and current dimensions,
call `step` from the existing generation timer, then render `snapshot()`. Keep
rendering outside kernel timing. The visual application source remains
unavailable in this checkout, so no GUI integration is claimed.

Run the executable example from the repository root:

```sh
python examples/compute/toolkit_demo.py --backend native --generations 10 --width 64 --height 40
```

The benchmark harness separates compilation, FFI generation, native build,
library load, per-call time, and managed-buffer bytes. It performs a narrow
same-host A/B comparison of the direct V1 and toolkit paths for Conway and
HighLife at 64×40, and measures the three new kernels. It does not repeat the
historical V1 benchmark suite. The recorded run is in
`reports/s3-compute-v2/cloud-benchmark.json`.
