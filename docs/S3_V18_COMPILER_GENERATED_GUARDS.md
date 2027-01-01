# S3 V18 — Compiler-generated fast/slow loop guards with original error semantics

**Status:** GO_EXPERIMENTAL; **NO-GO for compiler defaults, production, or merging while CI is unavailable**.

Parent: V17 S3 Draft PR #415, V17 S3-Benchmarks #60 and internal notes.
S3 Compact, DOOM, physical GPU, production runtimes, and host power
were not changed.

## 1. New compiler capability: no manual source guard

V17 required the S3 developer to write a `width >= 3` condition
explicitly. V18 can recognize a read-only S3 native
3×3 stencil with a **runtime width, without any source guard**.

The opt-in flag is
`X8664Backend(experimental_auto_guard_v18=True)`, also exposed
through `X8664Backend.scientific(...)` and
`generate_ffi_assembly(...)`. The default is `False`;
non-boolean flag values are rejected.

`auto_guard_v18.py` first checks bounded CFG/code-size budgets,
immutable i64 width parameter, no opaque calls or reference writes,
and no existing HP03-versioned fast path. It searches for a
single unambiguous width parameter that the existing V17 prover
can actually certify. If any precondition fails, the original
function is returned **unchanged**.

### Generated control flow

For a conventional two-level row-major stencil loop, V18 detects
the outermost natural loop, its unique unconditional preheader,
and its complete loop body including the inner loop.

The compiler adds a non-trapping signed i64 compare
`width >= 3` **at this existing preheader**, and chooses:

- TRUE: a cloned version of only the outer loop and its
  nested blocks, where V17 proves six intermediate TSLOAD
  bounds comparisons redundant; and
- FALSE: the complete **original loop**, with every original
  bounds check and arithmetic operation unchanged.

Initialization and function-exit blocks remain shared.
Cloned virtual registers and labels have fresh identities,
while registers whose values escape to shared exits retain
their original identities. Original loop induction variables
and stack memory objects are preserved, and the loop clone
reconnects only to the original shared exits.

A separately bounded **single-block leaf function** may use
full-block cloning, but the multi-block stencil does not
duplicate the entire function.

V18 does not move any original i64 TADD, TMUL, memory
load, store, or explicit trap. The fast loop still executes
the two original checked endpoint TSLOADs, before the six
intermediate loads, in the original order. A signed width
guard cannot overflow, throw, or access user memory.

### Certification and proof witnesses

The new synthesis deliberately reuses the **V17
`prove_dynamic_intervals_v17`** verifier: only source-
equivalent affine offsets `base + a*width + b`, same
slice pointer/length/type, two earlier successful checked
extreme-offset loads and true-edge dominance qualify.
V18 accepts exactly six such proven interior accesses,
all inside the compiler-created fast clone, and requires
that the original fallback's bounds markers remain intact.

The candidate source/IR has auditable witness entries
containing the dynamic width register, generated guard
edge, source block and indices of both checked
endpoints and six target loads. A nonunique width,
branching into a loop other than through the single
preheader, unknown opcode, call, write or excessive
code size causes fail-closed rejection.

**This is not arbitrary range analysis or a formal
machine-code equivalence proof.** The source/IR
mathematical interval reasoning uses known monotone
integer arithmetic and is not a new asymptotic algorithm.

## 2. Exception, diagnostics and instruction budget preservation

Full CFG cloning initially caused an observable problem:
the native runtime reported synthetic `__v18_autoguard_fast`
block labels instead of the original source block.
This was corrected in the x86 emitter so runtime
failure context uses the **original source label**
for trusted V18-generated fast blocks.

A second issue was logical instruction budget:
the compiler-created non-trapping guard must not consume
instructions from the S3 user's existing budget. The
emitter now treats only **trusted newly emitted V18 guard
blocks** as logically zero-cost, in per-instruction,
exact-segment, and loop-hybrid accounting modes.
Untrusted user-supplied lookalike labels do not receive
this exemption: the backend identifies new guards
relative to the original input CFG and validates
the three-instruction `TCONST/TREL/TBR3` guard shape.

The original slow path retains exactly its original
instruction content (except the single preheader
jump to the guard). Actual native x86 differential tests
compare original and V18 executable exit code, stdout,
and stderr for invalid indices, zero/short slice lengths,
negative widths, near-`i64` extremities and checked
addition overflow.

Budget equality was also tested with limits
**8, 16, 30, 40, 45, 55, 90, 120, 200, 500, 2000**
under **all three** instruction-budget accounting
modes. The tested normal completion and instruction-limit
errors matched exactly. This is bounded differential
evidence, not a proof for all possible machine states.

## 3. Independent native benchmark and design ablation

`S3-Benchmarks/benchmarks/v18_autoguard` contains a
synthetic unguarded S3 stencil for runtime widths
3, 5, 8, 16, 31, 48, 64 and heights 64, 256, 1,024.

The **same S3 O1 source and IR** are lowered with
V18 OFF and ON into actual Linux x86-64 Assembly;
GCC only assembles/links the S3-produced code.
A separate C independent arithmetic oracle supplies
exact checks and timed native library calls. The
C oracle is never substituted for a timed S3 kernel.

Three process sessions on **one WSL x86-64 machine**,
nine rotating rounds per workload/session:
**63 measurements**; 57 ratios >1 and six <1.
Aggregate median of all 63 gain ratios:
**1.070x** (approximately +7% in this harness).
Some larger loads regressed, so speedups are not
a CI gating condition or universal performance result.

### Full-function versus selective-loop clone

The initial valid but expensive design cloned
the entire function. A separate preliminary JSON
is retained, rather than erasing negative evidence:

| Measurement | Baseline | Whole function clone | Final selective loop clone |
|---|---:|---:|---:|
| Generated Assembly text | 125,953 B | 203,450 B | 140,302 B |
| Increase over baseline | — | +61.53% | +11.39% |

Selective cloning reduced Assembly source text
**31.04%** against the first attempt.

The x86 disassembler still shows a high **static**
duplication cost: `auto_stencil` had 517
static instructions/162 conditional branches
without V18 and 918/292 with final selective
versioning. The file size of the ELF shared
library can remain aligned to the same size.
These are static counts, not retired CPU PMU
instruction counts.

HP03-on: one additional full 21-workload session
passed correctness but is **not multi-host
coexistence qualification**. Generated HP03 fast
clones are excluded by the V18 fail-closed check.

## 4. Testing and release limitations

- V18 directed tests include actual compiled S3
  code, original failure diagnostics, strict source
  fallback, no duplicate guard, unknown side effects,
  noncanonical loop entry, existing manual guards,
  and low native instruction budgets across three
  modes; all directed tests must pass.
- Benchmark artifact tests verify every source hash,
  proof witness, parity flag, negative ratio, code
  expansion and the preserved whole-function
  negative-control dataset.
- A broader V10–V18 local suite is run separately
  with two known inherited failures explicitly
  deselected: stale FFI mock `predictive_exact`
  signature, and stale native vector opcode coverage.
  Neither failure was suppressed in the code.
- GitHub Actions previously refused to start jobs
  because of an account Actions budget limit.
  No claim of green CI; check the V18 Draft run.
- No merge/deploy/default enablement; S3 GPU,
  Compact and DOOM remain frozen.

**Next scientific decision:** perform real same-runtime,
multi-host benchmarks and an instruction-cache/code-size
cost analysis before global promotion. A subsequent
optimizer may avoid full cloned loop bodies by
introducing verified local guard dominance with
shared hot/cold code, but must maintain the same
exact error and logical-budget contract.
