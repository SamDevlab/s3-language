# S3 V12 — Native codegen, proof-carrying candidates and guarded GPU placement

**Decision:** GO_EXPERIMENTAL for V12 source emitter and IR candidate registry.
**NO-GO:** default compiler optimizer, native production dispatch, automatic GPU routing,
claims of mathematical discovery, or performance leadership over specialist GCC.
**Baseline:** S3 PR #408 (V11), stacked on experimental V10.3.
**Safety:** no compiler defaults changed; Compact and DOOM untouched.

## Actual changes in S3

1. `gf2_sparse_codegen_v12.py` emits a second *actual S3-language* cyclic GF(2)
   kernel, selected explicitly via
   `compile_certified_gf2_dynamic(..., algorithm="auto", codegen_variant="v12_sparse", enable_experimental=True)`.
   V11 `codegen_variant="v11_baseline"` and the original `algorithm="generic"`
   remain the defaults. The original source-derived GF(2) IR certificate is
   revalidated, and the generated S3 compiles to x86-64 assembly before GCC
   assembles/links it. Runtime input bounds and native parity smoke remain in
   place. Unproved cyclic structure and invalid variants reject.
2. Sparse runtime powering avoids bit-iteration past the highest set bit and
   performs expensive multiply/square only when required, using S3's supported
   `while` control flow. It is **not** a newly discovered algorithm, and the
   gains are workload-dependent. On an all-set coefficient, conditional branches
   may have their own cost. V11 remains available for A/B.
3. `verified_candidates_v12.py` introduces a deterministic, strictly
   opt-in registry that retains the original IR, registers GF(2) candidates
   only with the existing proven certificate, and additionally registers
   an **independent non-GF(2) signed-i64 identity family**. It proves
   `x+0=x`, `x*1=x`, `x/1=x` and moves of already proven identities by
   induction over a restricted one-block pure SSA IR. All signed i64 input
   values are valid; arbitrary arithmetic, memory, effects, branching, calls,
   mutable references and other unsupported cases are not candidates.
   It can emit a valid S3 identity kernel compiled and executed on x86-64.
   This is still compiler-adjacent, not a global IR pass.
4. `gpu/cost_dispatch_v12.py` is a **planning-only fail-closed** CPU/GPU
   placement model. GPU can be proposed only with exact workload/device/
   precision matches, eligibility, physical GPU parity, at least three
   distinct sessions of seven rounds each, an independently measured native
   CPU reference, and a conservative minimum observed benefit.
   It returns CPU otherwise. It cannot dispatch and never authorizes
   production execution; tests of hypothetical calibrations are not actual
   RX580 measurements.

## Measurement methodology

The V12 benchmark is in the S3-Benchmarks companion branch:
`benchmarks/v12_core/run_auto_native_v12.py`,
`compare_s3_native_v12.c` and `results_auto_native_v12.json`.

- Three S3-compiled native variants from the **same source IR certificate**:
  generic GF(2), V11 cyclic full-scan, and V12 cyclic sparse.
- Two independently compiled C/GCC references: a mathematically matched
  full-scan polynomial implementation, and a known sparse set-bit specialist.
- Nine rotating rounds, per-mode batch normalization, checksum sink;
  64 inputs checked with independent C and direct-state reference.
- Families: Rule 90 at 8/16/32 bits; rotation at 8/31;
  invertible 3-tap polynomial at 8/16/31.
- Horizons: 1, 64, 4096 and 1,000,003 generations.
- Real native S3 x86-64 under Windows/WSL GCC. S3 compiler uses O1;
  C references use GCC O3. Timings exclude source-IR proof/revalidation,
  while cold S3 build costs are recorded separately.
- Disassembly totals are *static whole-shared-object* counts including
  linking scaffolding; **not** dynamic instruction/PMU counts.

### Long horizon N = 1,000,003 (single machine/session, median ns)

| Family | W | V11 S3 | V12 S3 | GCC sparse | V11/V12 |
|---|---:|---:|---:|---:|---:|
| Rule 90 | 8 | 4294.8 | 699.2 | 64.8 | 6.14x |
| Rule 90 | 16 | 5034.2 | 651.4 | 59.25 | 7.73x |
| Rule 90 | 32 | 9521.6 | 840.6 | 68.25 | 11.33x |
| Rotation | 8 | 3301.8 | 836.8 | 119.45 | 3.95x |
| Rotation | 31 | 9863.8 | 1178.0 | 134.575 | 8.37x |
| Invertible 3-tap | 8 | 3274.0 | 1358.8 | 263.475 | 2.41x |
| Invertible 3-tap | 16 | 6326.0 | 1764.8 | 337.325 | 3.58x |
| Invertible 3-tap | 31 | 10143.2 | 3265.6 | 501.475 | 3.11x |

**Caution about N scaling:** On widths W=2^k, the cyclic Rule 90 operator
`A=R+R^-1` satisfies `A^(W/2)=0` over GF(2), so large-N benchmark
results are on a nilpotent family. Other circulant polynomials also have
special finite-period behavior for power-of-two widths. W=31 and
nonzero final states address part of this issue. No Big-O improvement is
claimed from fixed-W timing observations.

For scalar word widths W <= 32 with O(1) machine-word operations,
full-scan cyclic exponentiation has O(W log N) cost, and the generic
matrix algorithm has O(W^2 log N). Sparse multiplication in this
implementation scans through the highest set bit, not popcount alone;
its worst-case bound remains O(W log N). Real whole-program runtime
also depends on generated native instructions, cache, branch behavior,
compiler policy and runtime crossing overhead.

## Confidence and exclusions

The directed V12 tests prove only the restricted algebraic contract of the
candidate checkers, not general backend machine-code equivalence.
Actual output parity is checked on finite stress cases (including real x86
and extreme i64 values). Existing GPU V11 RX580 Vulkan data was NOT
recalibrated in this branch; the new planner will not accept its
single-session NumPy baseline as production-grade calibration.

**Next GO gate:** independent holdout workloads, repetitions across
sessions with CPU affinity/thermal notes, hardware PMU or qualified
instrumentation, native C CPU vs real RX580 full end-to-end measurements,
non-GF2 kernel speed comparisons, and broader S3 language/Compute CI.
Never merge/promote solely on these exploratory numbers.
