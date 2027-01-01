# S3 V12 — General Verified IR Strategy Registry, Checked-i64 Native Math and Evidence-Gated GPU Placement

**Status:** EXPERIMENTAL / no compiler default, deployment or general
production GPU routing changed.

## Objective

S3 V11 selected a proven GF(2) cyclic representation in a restricted
bitvector family. V12 builds a reusable **candidate registry over actual
S3 IR**, with at least two independent arithmetic proof families:
1. Source-certified GF(2) linear and cyclic bitvector operators.
2. **Non-GF(2) signed i64 checked arithmetic progressions**.

Every non-baseline candidate must be derived and *revalidated* from
the actual S3 IR. The registry cannot promote candidates from labels,
empirical outputs, filenames, or unverified speed claims.

## New S3 modules

### 1. \`verified_i64_progression.py\`

Proves \`update(x)=x+delta\` for an accepted straight-line S3 IR function:
- Exactly one i64 input and one i64 return, single basic block.
- Only i64 CONST/MOVE, checked ADD/NUMERIC_DIFFERENCE by constants,
  scalar private one-element mutable locals and constant-zero local
  memory indices.
- Rejects unknown calls, branches, multiplication, reference effects,
  unsupported operations and dead potentially trapping additions.
- All increments along the effective value path must have the SAME
  nonzero sign (or zero). Mixed increments reject because an
  intermediate checked overflow could differ from the final result.
- Source IR and delta bound in a SHA-256 certificate, which is
  rederived before execution.

For a fixed delta with monotone same-sign increments, the final signed
i64 endpoint being in range implies every intermediate value is in
range. Therefore applying N steps (N<=2^63-1) is exactly
\`state+N*delta\` if the final value is within checked-i64 bounds;
otherwise a checked-overflow failure is mandatory.

This is a known arithmetic progression and a restricted
domain-sensitive proof. Not a verified theorem about arbitrary S3
integer arithmetic or nonlinear affine recurrences.

### 2. \`verified_i64_native.py\`

Explicit opt-in bridge compiles genuine S3 source to S3 x86-64 assembly
through the current compiler and links it with GCC, which is the
assembler/linker **not a compiler of rewritten mathematical C**.

- Requires \`enable_experimental=True\`, original IR certificate valid.
- Generated S3 routine accepts runtime state and N (no compile per N).
- Python public API rederives original S3 IR proof per call.
- Checks i64 state/N, mathematically valid final endpoint, and
  intermediary i64 product before calling the native routine.
- If \`N*delta\` is beyond i64 but the final answer is still valid,
  falls back to exact Python big-integer math rather than invoking
  a potentially overflowing native product.
- Returns an error on original checked-i64 overflow.
- Independent IR/native differential tests, including near
  INT64_MIN/MAX, certificate forgery and private source mutation.
- This does not enable the S3 optimizer by default.

### 3. \`verified_strategy_registry.py\`

Discovers:
- \`BASELINE_S3_IR\` — unchanged source IR.
- \`I64_CHECKED_PROGRESSION\` — only when its actual source IR proof
  succeeds, with explicit runtime guards.
- \`GF2_GENERIC_MATRIX\` and \`GF2_CYCLIC_POLYNOMIAL\` — only
  when the existing V10/V11 source IR proof succeeds.

\`select_verified_strategy\` checks that all candidates and their
certificates rederive from the **same current IR** and uses observed,
paired native latency samples, verified parity, same host/workload,
cold compilation cost, proof cost, expected call count and a
conservative minimum speedup. Missing evidence or failed proof =
**baseline**. Cost observations are supplied by the caller and must
have at least seven finite positive samples; they are not manufactured
by the selector.

This is a library-level experimental selector, **not** a pass inserted
into all S3 compilations. Registry extensibility is architecture, not
a claim that all arbitrary mathematical domains are already solved.

### 4. \`gpu/empirical_dispatch.py\`

An opt-in empirical CPU/GPU route recommender:
- Reuses the existing GPU workload qualification and failure contract.
- Requires exact match for source hash, device/host fingerprint, task
  type, dimensions, steps, element size/buffers, precision and data
  residency.
- Requires >=7 paired finite end-to-end CPU/GPU samples, successful
  physical GPU execution/readback and output parity.
- GPU only recommended when it beats CPU by a configured margin
  AND all hard GPU safety checks pass.
- No calibration or unmatched workload means CPU fallback.
- NO GPU execution or production default dispatch change performed
  by this recommendation module.

## V12 experimental measurements

See sibling \`S3-Benchmarks/benchmarks/v12_core/\`.

### Checked-i64 progression real S3 native

For \`update(x)=x+7\`, N=1,000,000 on a single WSL x86-64 host:

| Method | Median per call |
|---|---:|
| Original S3 native \`update\` called N times | 4.1291 ms |
| Source-certified S3-native closed-form method | 5.44 ns |
| Independently written GCC -O3 closed form | 0.81 ns |

These are the **raw native C ABI** benchmarks, nine rotating rounds
and 64 differential states. A known progression changes O(N)
iterative work into O(1) word operations. This is **not scientific
novelty**, and the sub-1ns GCC baseline can be heavily affected by
compiler specialization, measurement resolution or harness overhead.

**End-to-end costs:** original IR compilation is separate;
certificate derivation ~0.271 ms; S3-native cold build plus 54
differential smoke checks ~98.6ms; proof-gated Python public call
median ~0.132ms. Raw 5.44ns and checked 0.132ms must not be
misrepresented as the same API performance.

At N=0, original S3 loop is ~4ns vs new native ~5.44ns, so
blindly enabling the fast path for tiny N could slow execution.

### Physical AMD RX580 Vulkan real calibration

\`gpu_calibration_v12.py\` obtains seven actual paired CPU/GPU
end-to-end samples on this host, using identical S3->WGSL resident
50-step Conway, full cell parity and safe buffers.

| Shape | CPU NumPy median | GPU total median | Safe experimental recommendation |
|---|---:|---:|---|
| 64x64 | 3.026 ms | 4.947 ms | CPU |
| 128x128 | 7.267 ms | 5.220 ms | GPU |

This decision is valid only for the exact calibrated shape,
precision, device and source. GPU physical readback and f32/i32
numerical restrictions apply. No general-purpose GPU crossover
threshold inferred.

### x86-64 Assembly inspection

\`profile_native_codegen_v12.py\` extracts actual disassembly with
\`objdump -d -M intel\`. At W32 the S3-generated cyclic code includes
~104 instructions in rotate, ~148 in multiply, ~185 in square and
~151 in dynamic entry point: about 588 STATIC instructions across
the four relevant functions (NOT dynamic executed instructions).
The compiled GCC C sparse-cyclic specialist entry has ~133 static
instructions, with helper code inlined. This is not an equal-
algorithm isolated backend comparison: specialist C uses sparse
set-bit iteration, and S3 uses fixed-width loops and helper calls.

Inspect branches, helper calls and stack traffic as **hypotheses** for
native codegen improvements, not proof that a fixed ratio of static
instructions explains performance. No PMU counts were captured.

## Test status

Targeted V12: 34 tests PASS; related V10/V11: 71 PASS;
optimizer/Compute/scalar promotion: 52 PASS;
physical GPU and qualification: 4 PASS;
V12 artifact validation: 5 PASS.

Combined total 166 selected tests passing across separately
executed suites; not a full S3 entire-repository regression run.
No integration to main/production, no auto-merge.

## Core next priorities

1. Audit proof checker and native codegen soundness independently.
   In particular, expand structural proof only with explicit
   overflow, branch and side-effect obligations.
2. Reduce S3-native instruction count and unnecessary helper
   loops; compare to matched C with identical mathematical algorithm.
3. Add measured cost calibration and an opt-in backend integration
   point for both GF(2) and i64 arithmetic, never from heuristic
   recognition alone.
4. Add safe amortized proof validation: immutable/trusted batch
   sessions rather than dropping per-call certificate checks.
5. Broaden candidate discovery to unseen kernels through
   independent holdouts and formal evidence.

**Compact and DOOM remain frozen. Windows remains on.**
