# S3 V13 — Verified native x86 optimizations and real physical GPU-vs-native CPU

**Decision:** GO_EXPERIMENTAL for two new opt-in source-derived S3 codegen
variants. **NO-GO** for global compiler promotion, automatic production
CPU/GPU dispatch or mathematical novelty claims.

## Compiler implementation
- The V12 original IR certificate gate is preserved and revalidated before
  lowering, with input/horizon bounds checked at runtime.
- `codegen_variant="v13_ctz"` uses existing S3 `i64_ctz` for bitset
  iteration and clears the least-significant active bit. On x86-64 S3
  emits `bsf` with the correct zero special case.
- `codegen_variant="v13_ctz_inline"` additionally removes the rotation
  helper-call boundary by emitting the shift/xor directly within the
  certified GF(2) hot loop.
- `enable_experimental=True` and `algorithm="auto"` are still required;
  the original `algorithm="generic"`, V11 and V12 codegens remain
  untouched as defaults. No production compiler pass was introduced.
- All operations are bounded to width 1..32 and signed i64 safe ranges.
  The transformation is known mathematics; certificate scope remains
  the restricted pure linear GF(2) source/IR verifier, not full
  machine-code formal verification.

## Native x86 measurement, one WSL host, 9 rotating rounds
The S3-Benchmarks companion repo contains a real S3-generated x86-64
A/B benchmark and independent GCC O3 C controls. GCC assembles/links
the S3-produced assembly; it never compiles the S3 algorithm from C.

At N=1,000,003 generations:

| Case | V12 native ns | V13 CTZ native ns | Speedup | GCC sparse ns |
|---|---:|---:|---:|---:|
| Rule90 W8 | 1057.2 | 738.4 | 1.43x | 105.1 |
| Rule90 W32 | 1616.2 | 762.8 | 2.12x | 103.25 |
| Invertible W16 | 1467.2 | 1269.8 | 1.16x | 364.48 |
| Invertible W31 | 3273.6 | 1619.6 | 2.02x | 537.6 |
| 5-tap W9 | 3114.8 | 2080.8 | 1.50x | 715.85 |
| 5-tap W23 | 8160.8 | 3259.8 | 2.50x | 1380.13 |
| 5-tap W29 | 7425.6 | 2877.6 | 2.58x | 1193.15 |

V13 still loses to GCC specialist. Some N=1 observations **regress**;
e.g. W9 5-tap V12 115.2 ns vs V13 128.8 ns. Global promotion
would be premature. All outputs passed independent C parity and
the original source/IR certificate path.

Direct V13 CTZ vs V13 CTZ+inline A/B (same run, N=1,000,003):
- W8: 1.01x; W23: 1.40x; W31: 1.92x; W32: 1.63x inlining gain.
- W31 static hot-function instructions (including ELF PLT in measured
  selection): 624 -> 563. This is *static assembly*, not a dynamic
  retired-instruction or CPU PMU measurement.
- The x86 assembly exposes substantial helper and branch costs.
  The remaining GCC gap should be addressed by general codegen work
  (inlining policy, register residence, branch lowering), not only by
  adding more GF(2)-specific kernels.

## Real physical CPU/GPU (native Windows)
A separate isolated Python environment with NumPy/WGPU and Zig C compiler
was prepared. Real S3->WGSL->Vulkan kernels ran on AMD Radeon RX 580
2048SP with readback. A standalone C source was compiled to native
Windows DLL with Zig `cc -O3`; its output and S3 GPU output matched
an independent NumPy Conway reference bit-for-bit.

Three **separate process sessions on the same computer**, seven timed
rounds per workload/session. Session 1 end-to-end medians:

| Conway workload | Windows native C | S3 GPU total | NumPy |
|---|---:|---:|---:|
| 64x64, 50 steps | 0.5176 ms | 9.0873 ms | 6.6412 ms |
| 128x128, 10 steps | 0.4245 ms | 7.0207 ms | 4.9761 ms |
| 128x128, 50 steps | 2.6165 ms | 13.0087 ms | 24.2382 ms |

The second and third sessions again showed C native faster than GPU
for all three tasks. GPU total includes shader pipeline use, upload,
dispatch and readback. C includes allocations, CPU loops and copying;
both exclude cold compilation. Actual C cold compile duration is **not
available**: the initial Zig subprocess timed out but left a
loadable DLL, which was subsequently verified via exact parity and
reused. No cold-build timing has been fabricated.

**Important reversal:** the GPU can beat vectorized NumPy for larger
Conway grids but still loses to the native C implementation on the
tested workloads. This is not an S3-native-CPU comparison. Results
are from one physical machine with close-in-time sessions and no
cross-machine confidence bound.

## Decision integrated with the S3 planner
Actual observed measurements were fed to the existing
`qualify_device_placement` fail-closed planner. All three workloads
returned CPU with `NO_CONSERVATIVE_GPU_GAIN`, three accepted session
records and no production routing.

## Qualification limits
- S3 V13 native tests, V11/V12 regressions and broader
  GF(2)/optimizer/Compute WSL tests passed in locally executed groups.
- Physical S3 GPU test subset: 6 tests passed on Windows.
- Benchmarks and artifact validators passed; source proof plus finite
  differential testing are not complete backend formal proofs.
- WSL lacked PMU/perf; static disassembly is not dynamic instruction count.
- Physical GPU tests were performed with guarded buffers below 131072
  bytes per buffer; i64 S3 cells narrow to verified i32 cells for this
  binary Conway workload, not a universal i64-on-GPU guarantee.
- Compact/DOOM frozen; no prod flags, deployment, merges or device
  power-state changes.

**Next priority:** CPU backend general optimization (avoid helper-call
overhead, improve register allocation and codegen), rigorous out-of-
sample A/B across additional native kernels, compare true S3 native
CPU against S3 GPU with same OS/harness, and hardware PMU analysis
when counters are available. Keep all new options opt-in.
