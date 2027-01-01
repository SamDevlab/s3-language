# S3 V16 — checked interval bounds for eight-neighbor stencils

**Decision: GO_EXPERIMENTAL. NO-GO for compiler defaults / production.**
Parent: V15 S3 Draft PR #413. No Compact/DOOM changes, GPU
runtime changes, deployment or main merges.

## Precise transformation

The new `bootstrap/s3/backends/x86_64/slice_interval_v16.py`
implements an opt-in signed i64 interval proof, exposed through
`X8664Backend(experimental_slice_interval_v16=True)`,
`X8664Backend.scientific(...)` and `generate_ffi_assembly(...)`.
The default is `False`, validated as a strict Python bool.

An access to `slice[base+k]` may omit its **bounds comparison only**
when two earlier, successfully **checked** S3 TSLOAD instructions
in the **same straight-line Assembly basic block** access the
**same slice pointer, length and element type**, at `base+lo`
and `base+hi`, such that `0 <= lo < k < hi <= 64`.

All slice loads, index computations, initialize checks, overflow
traps, instruction-budget accounting and the initial two checks
remain. No memory operation or branch is reordered.

### Why this interval is safe

Let signed-i64 base be `b`, offsets `a < k < c`,
`0 <= a < c <= 64`, and slice length `L`.

1. A successful original checked load at `b+a` establishes
   `0 <= b+a < L`.
2. Another successful original checked load at `b+c`, on
   the same immutable-for-this-basic-block slice/length,
   establishes `0 <= b+c < L`.
3. S3 signed-i64 additions are overflow-checked, and the
   addition instructions are **not removed**. Therefore,
   successful executions preserve the standard integer order
   `b+a < b+k < b+c`. It follows that `0 <= b+k < L`.
4. If an endpoint calculation overflows or an endpoint index
   is invalid, its original earlier runtime error still occurs.
   If an intermediate addition overflows, the original addition
   instruction still raises the same overflow trap.

This is a narrow mathematical argument for the stated source/IR
contract, **not** a whole-compiler or machine-code formal proof.

### Auditable witnesses

Each optimized load records a `SliceIntervalWitnessV16` with its
block label, target instruction index, two earlier checked-load
instruction indices, and the three offsets. Every record is
attached to `SliceIntervalProofV16Stats.proof_witnesses`;
the benchmark JSON binds it to the original S3 source SHA-256.

The pass recognizes only:
- Direct immutable-per-epoch i64 base registers;
- single i64 TADD with compile-time constant offset 0..64;
- exact TMOV value copies, with virtual-register generations;
- original checked TSLOADs as valid witness sources.

There is **no** inference across basic blocks, mutable memory,
calls, stores, TREF operations, unknown use/def opcodes or any
opcode outside a positive side-effect-free allowlist. Existing
HP03-proven loads cannot become witnesses. When HP03 has created
a proven `__fast_` copy, V16 conservatively leaves the whole
function unchanged, as in V15.

### Stencil example

For a 2D row-major grid of compile-time width `w` and a 3x3
neighborhood whose top-left index is `b`, the eight neighbor
offsets are:

`0, 1, 2, w, w+2, 2*w, 2*w+1, 2*w+2`.

The S3 program first reads offset 0 and offset `2*w+2`,
then the six interior offsets. When `2*w+2 <= 64`, V16
uses the two original successful checks to justify eliminating
the remaining six **bounds comparisons**, without eliminating
or reordering their actual memory loads.

Widths 8, 16 and 24 are tested with full native S3 programs.

## Correctness and native performance

**Directed V16 tests: 15 passed.** They include a signed-modular
8-bit exhaustive small-width analogy, i64 edge values,
negative and out-of-range indices, invalid lengths, overflows,
call and store barriers, unrelated slices and unknown offsets,
span >64, source default-off and HP03 conflict.

Both independently compiled x86 native variants gave *identical*
exit codes, stdout and stderr for tested invalid bounds and
overflow inputs. This checks actual failure behavior, not only
return values. Matched valid outputs were verified against
independent arithmetic sums.

Actual native S3 O1 x86 compiler A/B, GCC as assembler/linker
only, C as independent oracle + measurement harness, three
close-in-time sessions on one WSL Linux x86-64 host.
Nine rotating rounds per case, 3 widths x 3 heights.

After the final witness-audit revision, all 27 per-session
comparisons recorded a positive speedup. Median of those
27 ratios: **1.137x**. Selected median-of-session ratios:

| Grid | V16/V15 |
|---|---:|
| 8x64 | 1.135x |
| 8x1024 | 1.134x |
| 16x256 | 1.137x |
| 16x1024 | 1.160x |
| 24x256 | 1.162x |
| 24x1024 | 1.100x |

Exploratory runs **before** final witness logging recorded
occasional regressions (including ~0.774x and ~0.920x), and
the source/compiler timing is sensitive to host conditions.
They are not overwritten into claims of universal superiority.
All recorded final session outputs preserve independent parity.
No statistically independent host replication or PMU counters.

Static disassembly of each S3 stencil function fell from
464 to 439 instructions and 155 to 143 conditional branches.
These are *whole-function static disassembly counts*, not
dynamic retired-instruction counts. Cold compile times are
recorded separately from native compute time.

An explicit HP03-on experiment passed on all tested configurations,
but these exact S3 kernels **did not cause HP03 to create a
versioned fast path**. That is not proof of generalized HP03
coexistence; the defensive skip remains mandatory.

## Release gate

- V16 feature remains OFF by default.
- The S3 and S3-Benchmarks Draft PRs must pass required CI.
- The previous V15/V14 full suite includes two already-reproduced
  inherited failures (FFI mock predictive_exact mismatch and
  stale vector-opcode coverage). The current extended suite was
  rerun separately with only those two explicit deselections.
- GitHub Actions usage/budget previously prevented starting jobs;
  check the V16 run's live status before any merge.
- No production runtime, native GPU, Compact, DOOM, kernel
  auto-selector or release flags were changed.

**Next target:** guarded dynamic-width stencil intervals,
proof of adjacent offsets across loop induction variables with
correct overflow/trap semantics, real PMU and same-runtime
native CPU/GPU measurement. Never bypass first-guard failure
or pointer/length identity in pursuit of a benchmark gain.
