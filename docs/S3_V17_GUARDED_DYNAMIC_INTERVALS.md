# S3 V17 — Guarded dynamic-width stencil interval proofs

**Decision:** GO_EXPERIMENTAL, NO-GO for compiler defaults or production.
**Parent:** V16 S3 Draft PR #414. This is a native x86-64
optimization and does not modify Compact, DOOM, S3 GPU,
production deployments, or host power state.

## New technical capability

The new module
`bootstrap/s3/backends/x86_64/dynamic_interval_v17.py`
performs a conservative source/IR-bound dynamic-width proof
after HP02/HP03 and before x86 code generation. It is
available only through an explicit default-off flag:
`experimental_dynamic_interval_v17=True` on `X8664Backend`,
the `scientific` preset, or `generate_ffi_assembly`.
Non-boolean option values are rejected.

V16 required constant offsets in 0..64. V17 accepts
actual signed-i64 `width` as a function parameter and
proves load indices of the form

`base + a*width + b`

where `a in {0,1,2}` and `b` is a small compile-time
signed constant. The same affine base, slice pointer,
slice length and element type must be proven identical.
All intermediate index arithmetic, including overflow
checks, is still executed. Actual loads are never removed.

### Dominating guard and source-preserved fallback

The function must already have a compiled source condition
equivalent to `width >= 3`, represented in S3 Assembly by
`TREL relation=5` followed by `TBR3`. The true edge is
the negative-trit branch. The width must be an immutable
i64 parameter with **no** register definition anywhere in
the function. The true and false successors must differ.

V17 builds a CFG and tests **true-edge dominance**: remove
the source guard's true outgoing edge, then recompute
reachability. A block may be optimized only if it was
reachable originally but is unreachable after that edge
is removed. This avoids reasoning from a guard whose
false branch could also reach the target block.

**V17 does not synthesize the guard or fallback.** The
program's existing false branch is preserved unchanged.
A separate S3 native differential test uses *identical*
eight-neighbor calculations in both branches; only the
true branch becomes eligible. The loop benchmark uses
the program's explicitly defined width<3 fallback of
zero, since no 3x3 neighborhood exists for such widths.

Within a proven true branch, two earlier original
**checked** slice loads at `base` and
`base + 2*width + 2` establish the interval.
They must precede the six intermediate loads in the
**same straight-line basic block**.

For `width >= 3`, each of the eight 3x3-neighborhood
offsets

`0, 1, 2, width, width+2, 2*width, 2*width+1, 2*width+2`

lies between the two extremes. V17 marks only six
interior TSLOAD bounds comparisons as proven.
Each checked extreme load and all eight actual
memory reads remain. The optimizer never hoists
the arithmetic, reorders a trap, removes an i64
overflow check, or crosses a branch or memory
side-effect barrier.

The affine proof only accepts small coefficients
and constants, exact SSA virtual-register generations
and local value copies, with a narrow positive allowlist
of side-effect-free IR opcodes. Calls, writes, unknown
opcodes, and potential pointer/length mutations
invalidate the proof. Prior HP03-checked fast-loop
clones cause a conservative whole-function skip.

The dynamic `base` may be computed from loop
induction variables, e.g. `(y-1)*width+(x-1)`.
Its numerical value is treated as opaque but
stable for that one straight-line block. The
guard's **edge dominance** holds for every
iteration of the nested loops.

### Auditable proof records

Every eliminated bounds comparison has a
`DynamicIntervalWitnessV17` containing:
source basic block, both earlier checked-load
positions, eliminated-load position, symbolic
dynamic offsets, immutable width parameter and
dominating guard true edge. Companion benchmark
JSON records the original S3 source SHA-256
and each witness. These are **source/IR evidence**;
they are not independently machine-verified
formal backend proofs.

## Native correctness and performance

Directed tests compile S3 source to actual Linux
x86-64 ELF and compare:
- Valid eight-neighbor results for multiple runtime
  widths against independent Python arithmetic;
- Real nested-loop stencil outputs on width 3..64;
- Invalid pointers/lengths, negative and out-of-range
  indices, near-min/max i64 and overflow inputs;
- Exact native subprocess exit code, stdout and
  stderr on the tested failure inputs;
- Guard mismatch, false-edge reachability,
  fallback preservation and strict default-off;
- HP03 fail-closed fast-clone check.

At documentation time the V17 directed suite passed.
The companion S3-Benchmarks project records actual
native S3 O1 x86 A/B from the **same S3 IR**, GCC
only assembling/linking generated output. A C
oracle times two S3 ELF libraries and independently
checks the eight-neighbor sums.

Three separate process sessions on **one**
Linux/WSL x86-64 host, each with nine rotating
rounds across 7 runtime widths (3,5,8,16,31,48,64)
and 3 heights (64,256,1024): 63 case-session
comparisons. 58 had speedup >1, 5 regressed.
Aggregate median of ratios **1.120x**.
Earlier and later sessions may differ from this;
individual regressions are preserved in JSON.
These measurements are not a multi-machine
confidence interval or universal compiler claim.

Static disassembly (not PMU execution counts):
- `dynamic_neighbor`: 363 -> 351 instructions,
  139 -> 133 conditional branches.
- `dynamic_stencil`: 544 -> 519 instructions,
  169 -> 157 conditional branches.

An HP03-on ablation passed parity but includes
performance regressions on the same single host.
This does **not** qualify generalized V17+HP03
coexistence or justify production auto-selection.

## Explicit scientific limitations and release gates

- The procedure is a recognized monotone affine
  interval proof, not a novel Big-O algorithm.
  Complexity of stencil computation remains
  O(width*height).
- V17 needs a pre-existing runtime `width>=3`
  source guard with dominating true edge; it does
  **not** insert a guard and synthesize a cloned
  slow/fast loop automatically.
- The proof recognizes only local affine index
  expressions and two earlier actual checked
  slice loads in one block, not arbitrary
  multi-block interval or alias analysis.
- No dynamic CPU PMU data; one physical host.
- Wider regression testing excludes two
  known inherited tests previously reproduced
  as failing on unchanged older bases:
  the FFI mock `predictive_exact` mismatch,
  and stale native vector-opcode coverage.
  They must be reconciled independently.
- GitHub Actions has previously refused to
  start jobs for account budget limits. CI
  must be checked on this PR separately.
- Production defaults, S3 GPU/Compact/DOOM
  and merges are unchanged.

**Next justified goal:** compiler-synthesized
entry guard with fallback-cloned loop and
certified dominance/overflow semantics, then
same-runtime multi-host performance trials.
