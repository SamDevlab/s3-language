# S3 V14 — General x86-64 backend audit and actual S3 native CPU vs S3 GPU

**Status: GO_EXPERIMENTAL / NO-GO for production promotion.**
Parent: V13 Draft S3 PR #411 and V13 S3-Benchmarks PR #56.
No change to compiler defaults, Compact, DOOM, Windows power, or production.

## 1. A real general compiler change beyond GF(2)

Added `bootstrap/s3/backends/x86_64/asm_peephole_v14.py` and
`experimental_asm_peephole_v14: bool = False` to
`X8664Backend`/`generate_ffi_assembly`.

This opt-in post-emission pass works **on generated native x86 text**,
independently of kernel name or mathematical problem. It deletes only
these instruction-local flag-neutral identities:

- `mov r64, r64`, excluding 32-bit moves that clear upper bits;
- `lea r64, [r64]`;
- unconditional `jmp label` when the very next source line is
  `label:`, with no intervening directive.

It does NOT delete bounds checks, frame guards, dynamic budgets,
arithmetic, conditional branches or traps. The generated original
Assembly remains the default. The pass is idempotent.

Directed unit/native x86 FFI tests passed; independent C oracles checked
integer identity, sum-to-N, popcount and input boundaries.

### General native A/B from the same S3 IR
Actual S3 O1 -> native x86 assembly -> GCC assembler/linker; an
independent C harness calls both generated ELF libraries. Three close
sessions, nine alternating rounds each, no Python calls within the
timed loop. Three separate S3 mathematical functions (non-GF(2)-
specific): sum of squares, factorial and integer bit count.

Ten fall-through jumps were removed in this corpus, but speedups were
not consistent. Representative ratios (experimental/backend over
baseline, higher is better):

| Kernel | Session 1 | Session 2 | Session 3 |
|---|---:|---:|---:|
| Sum squares, n=32 | 0.995x | 1.297x | 1.122x |
| Sum squares, n=512 | 1.098x | 1.297x | 1.114x |
| Sum squares, n=4096 | 1.247x | 0.772x | 1.230x |
| Factorial, n=12 | 1.079x | 1.143x | 1.027x |
| Count bits, 31 set bits | 0.824x | 0.729x | 0.948x |

**Conclusion:** no global GO. Very small runtimes are sensitive to
noise; a compact code image does not guarantee faster execution.
The new pass remains an explicit research opt-in, not a production
codegen default. More important bottlenecks are guard/branch
overheads, register movement, and memory indexing.

Ablation on Conway CPU also compared the existing LOOP_HYBRID versus
EXACT_SEGMENT logical instruction-budget mode, with and without
the new peephole. EXACT_SEGMENT did not consistently improve
Conway in this WSL campaign. These modes remain unchanged.

## 2. The same Conway computation on actual S3 native CPU and S3 GPU

The S3 GPU source is the existing
`examples/gpu_v3/conway_gpu.s3`, compiled to WGSL and run on the
physical AMD Radeon RX 580 2048SP under Windows/Vulkan.

The S3 native CPU source is
`S3-Benchmarks/benchmarks/v14_core/conway_s3_cpu.s3`, compiled by
the S3 native x86-64 backend into Linux ELF. A Python ctypes host
allocates ping-pong i64 slices and calls the exported S3 function
once per generation. The **cell computation itself is S3 native,
not a C substitute**. Each update covers all interior cells and
maintains zero outer boundaries, matching GPU semantics.

Exact same NumPy-seeded initial i32 binary grids were persisted in
the benchmark repo. Final CPU outputs were independently validated
against a Python Conway oracle and against the SHA-256 hash of
physical GPU readback verified against NumPy. Three identical
input/output pairs passed full parity.

Each configuration ran 2 warmups + 7 rounds per engine. Medians:

| Grid / generations | S3 native CPU (WSL) | S3 GPU total (Windows) | Winning engine |
|---|---:|---:|---|
| 64x64 / 50 | 7.734 ms | 8.174 ms | S3 CPU by 1.06x |
| 128x128 / 10 | 11.533 ms | 5.279 ms | S3 GPU by 2.18x |
| 128x128 / 50 | 23.805 ms | 7.060 ms | S3 GPU by 3.37x |

**This is not a same-runtime-platform production dispatch test.**
The CPU engine runs within Linux/WSL and handles i64 arrays; the GPU
runs Windows/Vulkan, with a verified i64->i32 narrowing contract for
binary cells. CPU timing includes host slice allocation and one
ctypes FFI per generation; GPU total includes upload, dispatch and
readback. Both exclude cold compilation. The CPU uses a different
S3 *source implementation* of the same Conway rule; matching test
vectors are differential evidence, not general formal equivalence.

Previous V13 tests independently showed optimized Windows native C
could beat S3 GPU for these sizes. Thus "GPU beats S3 native CPU"
and "GPU beats an optimized C CPU" are **different claims**.
Do not use cross-OS numbers to qualify production GPU placement;
the guarded placement policy remains unchanged.

## 3. Fail-closed findings and next scientific priority

- Source semantics for S3 slicing require i64-typed index
  identifiers on this compilation path; nested index expressions
  can fall back to tryte index inference. CPU source explicitly
  precomputes i64 index locals and compiles correctly. This is a
  useful ergonomic/compiler issue for a future independent PR.
- The existing `compact-ea` memory-addressing policy was tested
  for this Conway function. It **fell back** because initialization
  proof did not authorize indexed paths; no safety guard was bypassed.
- WSL has no usable CPU PMU/`perf` in this environment.
  Assembly static counts are not dynamic retired instructions.
- Broad native+GF(2)+Compute+optimizer suite produced **two
  failures** also reproduced on the untouched V13 branch:
  `test_ffi_capability.py::test_shared_library_compiles_with_requested_optimization_and_syntax_mode`
  (mock compiler missing `predictive_exact` keyword), and
  `test_native_x86_64.py::test_native_backend_emits_every_current_opcode`
  (outdated fixture coverage for newer vector opcodes).
  V14 itself passed directed tests and independent artifact tests.
  The two baseline failures were not concealed or "fixed" by weakening tests.
- GitHub Actions previously refused to start jobs due to account
  budget. CI must be run after availability is restored; local
  correctness does not imply CI approval.

**Next research sequence:** improve general x86 guarded slice indexing,
register residence and branch lowering with proofs, matched
native S3 CPU benchmarking, and eventually test both CPU and GPU
in the same OS/runtime environment or with clearly normalized
cross-runtime overhead. No code should be promoted based only
on a single host or these microbenchmarks.
