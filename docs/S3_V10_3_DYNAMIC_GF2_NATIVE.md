# S3 V10.3 — Certified Dynamic-N GF(2) Native Kernel

**Status: GO_EXPERIMENTAL for a restricted native API; NO-GO for automatic
compiler promotion, production, or a best-known-algorithm claim.**

## Technical advance

The V10.2 kernel specialized the S3 code at build time for a fixed
number of generations N. The V10.3 implementation in
\`bootstrap/s3/gf2_dynamic_native.py\` compiles **one S3 shared object
for any runtime value of N** in 0 .. 2^63-1. There is NO recompilation
per N.

The compilation flow is:

1. Compile source S3 to verified IR with predictive_exact=False.
2. Certify source-aware GF(2) linearity using the V10.1 restricted
   deterministic IR proof checker, width 1 .. 32 bits.
3. Explicitly request experimental native compilation.
4. Revalidate the original IR/certificate binding.
5. Emit S3 source with a runtime state, runtime generations, bitpacked
   matrix columns and mutable scratch arrays.
6. Compile with the **actual S3 x86-64 backend**; GCC is only the
   assembler/linker for the S3-generated assembly.
7. Run deterministic native-vs-proof-gated reference smoke tests across
   multiple generation counts.
8. Expose a guarded Python API that rechecks the bound source IR
   certificate and input domain before invoking native code.

The generated S3 kernel uses binary GF(2) matrix repeated squaring.
It accepts different N values in the same shared library.

### Usage

\`\`\`python
from bootstrap.s3.gf2_ir_certificate import certify_gf2_ir
from bootstrap.s3.gf2_dynamic_native import compile_certified_gf2_dynamic

cert = certify_gf2_ir(ir, "update", width=8)
with compile_certified_gf2_dynamic(
    ir, cert, enable_experimental=True
) as dynamic:
    print(dynamic.run(173, 31))
    print(dynamic.run(173, 1_000_000))  # Same native binary
    print(dynamic.manifest)
\`\`\`

## Safety contract

- The original source S3 IR must meet all V10.1 proof requirements:
  one i64 state parameter/return, width <=32, pure straight-line
  GF(2) bitvector operations, no unsupported branch/effects.
- No black-box randomized guess can authorize this exact native path.
- \`enable_experimental=True\` is mandatory.
- Public calls reject non-integer states/generations, negative N, N>2^63-1,
  states outside width, invalid/tampered bound certificates and closed
  handles.
- The runtime re-derives the original structural proof every public call.
- Native smoke tests validate output at N=0,1,2,3,7,31,128,4096,1e6
  with basis/boundary/structured states before the library is returned.
- The bound certificate is a trusted structural argument for the
  restricted source IR under S3 bitvector semantics, not independent
  machine-checked correctness of all generated native x86-64 code.
- The raw exported C ABI symbol does not recheck proof or inputs; it
  must only be invoked through the guarded wrapper by callers who
  require those safety properties.
- No change to the main compiler pipeline or default optimization flags.

## Mathematical complexity

For W<=32 in a unit-cost 64-bit word model:
- The generic apply function reads W columns and does O(W)
  word arithmetic.
- Squaring the matrix applies it to W columns: O(W^2) word operations.
- Repeated squaring performs O(log(N+1)) rounds for runtime N.
- Thus native runtime dynamic-N cost: O(W^2 log(N+1)) word operations,
  plus O(W) initialization; for fixed width W, logarithmic in N.
- Matrix columns and scratch occupy O(W) 64-bit words, representing
  O(W^2) logical matrix bits.
- **This is a known algorithm**, not a novel asymptotic complexity
  discovery. The specialized cyclic polynomial algorithm uses a
  different representation and can be dramatically faster.

## Measured benchmarks (exploratory)

See \`SamDevlab/S3-Benchmarks\` V10.3
\`benchmarks/v10_algorithm_discovery/native_gf2_dynamic_results_v10_3.json\`.

One Windows/WSL x86-64 CPU, GCC -O3 independent C harness,
nine alternating native timing rounds, runtime N=1,000,000.
Every measurement validates 64 state inputs against independent
reference implementations before the timing loop.

| width | C direct loop | S3 dynamic raw native | C same generic matrix algorithm | C cyclic polynomial specialist |
|---|---:|---:|---:|---:|
| 8 | 1.36165 ms | 3.315 us | 1.227 us | 0.03537 us |
| 16 | 1.40345 ms | 10.760 us | 3.900 us | 0.05488 us |

Interpretation:
- S3 is about **2.7–2.8x slower** than GCC with essentially the
  same generic column-matrix repeated-squaring algorithm.
- Against the stronger cyclic polynomial specialist GCC reference,
  S3 is about **94x** slower at W=8 and **196x** slower at W=16.
- Direct N-step evolution is significantly slower than both fast paths
  at this N, but it is not the strongest known competing algorithm.
- No universal speedup, mathematical novelty or CPU-general result
  follows from one machine/session. Extremely fast C specialist
  timings need noise-aware independent replication.

### Total cost vs native kernel cost (critical distinction)

| width | IR GF(2) certificate derivation | dynamic native cold build incl. smoke | checked Python public call at N=1e6 |
|---|---:|---:|---:|
| 8 | 0.691 ms | 208.705 ms | 0.409 ms |
| 16 | 0.499 ms | 255.765 ms | 0.453 ms |

The checked API calls the full IR verifier/certifier on every call:
**its latency is much greater than the raw native execution time**.
Raw direct C ABI calls used in the timing harness deliberately
exclude this cost. A safe batched session or independently proven
certificate-cache invalidation scheme would be needed before making
end-to-end commercial performance claims; simply bypassing the
proof check would violate the safety contract.

## Verification

New tests: \`tests/test_s3_v10_gf2_dynamic_native.py\`.
- Validated W=8, W=16, and W=32.
- N=0,1,2,3,7,31,64,65,1000,10000,1000000 and i64 upper boundary
  for W=32 in one compiled kernel per width.
- Full 256-state comparison at W=8 across dynamic N values.
- Cross-reference against original S3 IR for bounded N.
- Large-N checks against certificate-gated GF(2) Python reference.
- Explicit opt-in and proof invalidation rejected.
- Original ordinary S3 compilation unaffected.
- Actual S3 x86-64 output; GCC only assembles/links.

## Next scientific gate (not implemented)

1. Internal and ideally external audit of the IR checker's soundness
   and native codegen trust assumptions.
2. Reduce per-call proof verification overhead **without sacrificing**
   soundness, e.g. an audited immutable certificate-bound native
   session that amortizes proof checks for a batch of calls.
3. Improve algorithm selection for cyclic kernels: detect cyclic
   structure only with a sound proof, choose specialized polynomial
   powering when justified, then compare with state-of-art GCC.
4. Compare codegen at equal mathematical IR and operation counts,
   focusing on the ~2.7x generic-matrix backend gap.
5. Keep Compact and DOOM frozen; Windows stays on; Draft PR only.
