# S3 V15 — Safe repeated slice bounds checks, x86-64

**Status: GO_EXPERIMENTAL / NO-GO for compiler-wide auto enablement.**

Parent: Draft S3 V14 PR #412, S3-Benchmarks V14 PR #57,
internal notes. S3 Compact, DOOM, GPU runtimes,
production compiler flags and Windows power state untouched.

## What actually changed

The native x86 backend now accepts an explicit opt-in:
`X8664Backend(experimental_slice_bounds_reuse_v15=True)`,
`generate_ffi_assembly(..., experimental_slice_bounds_reuse_v15=True)`,
or the equivalent scientific preset. The default is `False`;
anything except a Python bool is rejected.

The new backend pass is located at
`bootstrap/s3/backends/x86_64/slice_bounds_reuse_v15.py`.
It runs **after** the existing HP-02 scalar promotion, HP-03
loop-versioning, LICM and post-HP cleanup, and **before** native
register allocation and code emission.

### Proof boundary

When two actual TSLOAD instructions occur in the same sequential
basic block with the same provable slice pointer, length, index
and element type, a successful first *checked* TSLOAD proves the
second index is within the same bounds.

The first bounds check stays. The second TSLOAD (memory read)
also stays; only its duplicate index/length check is removed
by the existing bounds_proven lowering. Other checks, logical
instruction-budget accounting, initialization guards, calls and
memory reads are preserved.

The pass uses source virtual-register generations and exact
value-numbering of loads from the same non-escaped local length-one
scalar memory slot. If any such source has changed, the identity
no longer matches. It clears all proof facts on calls, stores,
references, unknown use/def opcodes and other potential memory
mutations. It never proves that different indices are in range,
and cannot propagate proofs across branches.

**HP03 conflict gate:** If a function contains HP03 fast-copy
blocks with already proven bounds, the V15 pass refuses to modify
that function. This was added only after measuring negative
interaction with HP03. The before-guard regression dataset is
retained; after the guard, HP03-on generated x86 assembly is
byte-for-byte identical whether V15 is enabled or not.

This is a limited local proof, not a general alias analysis,
a symbolic interval proof, or a mathematical discovery.

## Native performance results: isolated HP03-disabled A/B

True S3 O1 -> x86 assembly -> GCC ELF assembler/linker, independent
C measurement harness and arithmetic oracle. Two S3 functions
read each element twice or three times. Arrays have 64, 1,024
or 8,192 signed-i64 elements. Native code is called from the
C harness to avoid Python FFI time contamination. Three
separate close-in-time same-host sessions; nine alternating
rounds per session. No PMU data.

Median of per-session relative speedups (higher is faster):

| Kernel | 64 elements | 1,024 elements | 8,192 elements |
|---|---:|---:|---:|
| Two reads | 1.10x | 1.03x | 1.10x |
| Three reads | 1.24x | 1.39x | 1.40x |

Not all samples improved: two reads at 1,024 elements was
0.84x in session 2, showing host/runtime noise and layout effects.
No global compiler-wide performance claim follows from this.

With HP03 disabled, local proofs removed one repeated checked
load in the two-read kernel and two in the three-read kernel.
The 64-bit x86 disassembly hot functions reduced:
- two-read: 96 -> 92 static instructions, conditional branches 30 -> 28;
- three-read: 110 -> 102 static instructions, branches 36 -> 32.

These are **static disassembly counts**, not PMU retired
instructions or proofs of a microarchitecture bottleneck.

## HP03 interaction and explicit NO-GO evidence

Before the conflict gate, applying V15 after HP03 had no
improvement on HP03's already-proven hot path, but changed slow
copy layout; in one session the three-read 8,192-element
kernel regressed to 0.764x relative to HP03 alone.

After the gate, both HP03 test kernels are fully skipped by
V15 and the output x86 assembly is identical to the baseline.
The guard result is validated by tests and stored alongside
the original pre-guard JSON. Apparent latency differences
between identical-assembly builds are **measurement noise**,
not an optimizer gain/loss.

## Correctness and limits

- Directed tests cover exact duplicate bounds, pointer/length/
  index differences, memory-write barriers, external call
  barriers, HP03 conflict, strict opt-in, invalid negative/out-of-
  range indices and real compiled x86 outputs.
- The native oracle checks zero-length, partial and full
  prefix sums for all six benchmark cases across all samples.
- Existing GF(2), S3 Compute, native backend and optimization
  regressions are run separately. The prior V14 campaign
  identified two unrelated inherited test failures: legacy
  FFI mock missing predictive_exact and legacy test missing
  newer vector opcodes. They are not fixed by this PR.
- WSL native x86 execution is not physical GPU validation;
  S3 V14 GPU data remain separate. CPU PMU is unavailable.
- No compiler-wide defaults or production runtime were altered.

**Next scientific gate:** generalized safely proven index ranges
for neighboring offsets (e.g. stencil), optimized register residence
and fewer redundant guard branches. Require independent or
multi-host measurement, overflow/trap-aware proofs and full CI
before attempting production auto-selection.
