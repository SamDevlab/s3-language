# S3 V11 — Core Language/Compiler: Certified Automatic Algorithm Selection and GPU Qualification

**Status:** EXPERIMENTAL CORE ADVANCE / NO-GO FOR PRODUCTION DEFAULTS.
**Scope:** real S3 language, IR proof, mathematical representation choice,
S3-generated x86-64 native code, physical RX580/Vulkan GPU validation.

## Why this campaign differs from V6–V10

V6–V9 mostly repeated measurements of known mathematical families,
even after improving methods. V10 added an IR proof gate and a
source-certified dynamic GF(2) native interpreter, but still **always
chose a generic column-matrix algorithm**, leaving the known high
performance cyclic/polynomial implementation unused.

V11 introduces an **automatic choice of algorithm representation**
based on the exact mathematical structure of the S3 IR, rather than
a rule name, source string/regex or a benchmark-specific special case.

This is a verified optimization of **a restricted algorithm family**,
not a general-purpose unknown algorithm invention machine.

## 1. What was implemented in the S3 compiler ecosystem

New \`bootstrap/s3/gf2_algorithm_selection.py\`:
- Consumes the original source-derived GF(2) IR certificate from V10.1.
- Revalidates it against the actual S3 IR before any selection.
- Checks each certified output basis column \`A(e_i)\` against a cyclic
  rotation of \`A(e_0)\`. If and only if all columns match, the
  map is a circulant GF(2) operator.
- By linearity proved by the IR checker, this gives the identity
  \`A(x) = p(x) * x mod (x^W-1)\`, where \`p=A(e_0)\`.
- Picks **GF2_CYCLIC_POLYNOMIAL** when proven circulant; otherwise
  falls back safely to **GF2_GENERIC_MATRIX**.
- Generates a **real S3-language native dynamic-N polynomial kernel**:
  GF(2) cyclic multiplication, characteristic-2 polynomial squaring,
  repeated binary powering and a runtime state/N argument.

Extended \`bootstrap/s3/gf2_dynamic_native.py\`:
- Preserved the original default \`algorithm="generic"\`.
- Adds explicit experimental \`algorithm="auto"\` or \`"cyclic"\`.
- Rejects forced cyclic if the source IR matrix is not proven circulant.
- Retains \`enable_experimental=True\`, full certificate revalidation on
  public API calls and deterministic machine-code differential smoke checks.
- Records the chosen algorithm and proof basis in the artifact manifest.
- No changes to \`compile_source\`, native optimization defaults or
  production S3 codegen flag.

The selected specialist is **not C**. S3's existing frontend and
x86-64 backend compile generated S3 source to native assembly; GCC
only assembles and links the resulting ELF.

## 2. Source-aware proof boundary

Given W-bit input x and a fully certified linear map A in GF(2)^W,
let R be cyclic rotation of W-bit vectors and p=A(e_0).
If A(e_i)=R^i(p) for all i=0..W-1, then for any x,
A(x)= XOR_i x_i R^i(p), exactly the polynomial cyclic convolution
p*x modulo x^W-1. No random sampling is used to establish this
equivalence.

**Proof is conditional on the existing restricted IR checker**:
one i64 input/return, width <=32, pure supported straight-line
GF(2) operations, declared domain, no unsupported branching/
references/effects. This is not machine-checked meta-verification
of the S3 compiler backend. Actual generated machine-code validity
is still tested differentially on bounded inputs.

## 3. Real x86-64 S3 benchmark, GCC independent reference

Source & JSON:
\`S3-Benchmarks/benchmarks/v11_core/run_auto_native_v11.py\`,
\`compare_s3_native_auto.c\` and
\`results_auto_native_v11.json\`.

Same S3 source and same deterministic certificate, two S3-compiled
kernels (generic, auto-selected specialist), one independent GCC
cyclic-polynomial reference. Nine alternating rounds and 64
differential checks per N. Single local Windows/WSL host.

At N=1,000,000:

| W | S3 generic matrix | S3 auto polynomial | Gain vs S3 generic | GCC cyclic specialist |
|---|---:|---:|---:|---:|
| 8 | 3.266 us | 2.538 us | 1.29x | 0.0296 us |
| 16 | 9.962 us | 5.205 us | 1.91x | 0.0481 us |
| 32 | 36.094 us | 10.368 us | 3.48x | 0.0584 us |

**Positive:** the exact, automatic representation change improves
the S3 native runtime for all three observed widths in this session.

**Critical remaining gap:** the specialized C GCC reference is
still approximately 86x, 108x and 178x faster than the optimized S3
counterpart at W=8,16,32. Comparing equal algorithms and emitted
assembly remains a codegen priority, not a claim of new mathematics.

These are exploratory sub-microsecond/low-microsecond timings; one
machine/session and compiler configurations differ. N=1e6 is a fixed
horizon selected for the comparison, not a complete asymptotic proof.
The classic GF(2) cyclic polynomial method is already known.

## 4. Physical GPU: RX580 on Windows, not an invented GPU capability

Existing S3 GPU backend \`bootstrap/s3/gpu/\` compiles S3 to WGSL.
On Windows, an existing \`.venv_gpu\` sees AMD RX 580 2048SP,
Vulkan, AMD proprietary driver 26.1.1, DiscreteGPU.
A real physical GPU kernel test was executed successfully for S3
vector, stencil, Conway and matrix kernels; qualifying/fallback
tests also passed.

New independent campaign benchmarks:
\`S3-Benchmarks/benchmarks/v11_core/gpu_physical_v11.py\`
and \`gpu_resident_conway_v11.py\`.

Small AXPY GPU with S3->WGSL, actual dispatch and readback
(\`allow_narrowing=True\`, f64 S3 -> f32 GPU):
- N=1024: GPU total 2.635ms vs CPU NumPy 0.003ms.
- N=4096: GPU total 2.582ms vs CPU NumPy 0.0059ms.
- N=16384: GPU total 2.490ms vs CPU NumPy 0.0067ms.
Existing qualification correctly flags GPU as **NOT justified** for
these small transfer-bound workloads.

GPU-resident S3 Conway with 50 steps, buffers maintained on GPU
between shader passes; full parity to NumPy reference:
- 64x64: GPU total 8.949ms vs CPU NumPy 3.452ms (CPU faster).
- 128x128: GPU total 7.687ms vs CPU NumPy 12.485ms
  (**GPU ~1.62x faster end to end** for this particular workload).

Both tests stayed within conservative GPU buffer sizes:
<=65,536 bytes per storage buffer in the 128x128 case.
The Conway GPU kernel narrows bounded S3 i64 cell values to i32
in WGSL (the values are only 0/1); no universal i64 GPU behavior
is claimed.

**GPU lesson:** GPU capability is present and functional, but cost-
aware device placement depends on transfer, residency, intensity,
correctness, numerical narrowing and hardware qualification.
Physical presence alone is not a reason to dispatch GPU.

## 5. Explicit research decisions

**GO experimental:**
- Cert-driven automatic GF(2) representation selection without
  algorithm names; fall back to generic on unproved cyclic structure.
- Real S3-native codegen parity and measured improvement.
- Physical S3 GPU compilation/dispatch/readback verified, and
  positive resident 128x128 Conway result reproduced in bounded
  local tests.

**NO-GO:**
- Default compiler auto-pass/production promotion.
- Claims of discovering a new mathematical algorithm or improving
  the best-known asymptotic complexity.
- Declaring S3 faster than specialist GCC.
- Automatically dispatching to GPU from only this small calibration.
- Allowing unsafe GPU buffers or silently widening/narrowing semantics.

## 6. Next core-language milestones

P0: **General compiler optimization search architecture.**
Implement a candidate registry over *verified IR* (not just GF(2))
with candidate generation, explicit semantic/overflow proof,
feature-based cost model, deterministic selection and fail-closed
fallback. Keep mathematical discovery distinct from codegen.

P0: **Native codegen gap.**
Inspect assembly for cyclic multiplication/squaring, remove
unnecessary loops, branches and spills only with differential
correctness checks; benchmark against algorithm-matched GCC C.

P1: **GPU cost-aware dispatcher.**
Use the existing GPU eligibility/fallback contract plus measurement
calibration for workload shape, transfer bytes, residency, precision
and expected repeated invocations. Require parity and guardrails
before automatic GPU routing. Avoid extrapolating from 1–2 points.

P1: **Broader compiler language validation.**
Run cross-module, generics, references, checked arithmetic,
ternary and S3 Compute regression tests before any production flag.

Compact and DOOM remain frozen. Windows remains on. All changes
remain isolated Draft PRs stacked on V10; no main merge or deploy.
