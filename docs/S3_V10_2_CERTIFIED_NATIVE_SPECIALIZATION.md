# S3 V10.2 — Source-certified GF(2) native specialization (experimental)

## Scope

Experimental opt-in compiler bridge in
\`bootstrap/s3/gf2_certified_native.py\`. This consumes **real S3 IR**
and the deterministic **V10.1 structural GF(2) certificate**, deriving
a new S3 function for a **fixed generation count**. The result is compiled
using the standard S3 frontend/optimizer/x86-64 backend and linked by GCC
from **S3-produced assembly**. There is no ordinary C translation of the
mathematical function.

**This is not a general automatic IR optimization pass, not a dynamic
generation-count runtime, not an end-to-end formal compiler proof, and
not activated by default in \`compile_source\`.**

## Experimental usage

\`\`\`python
from bootstrap.s3.pipeline import compile_source, OptimizationLevel
from bootstrap.s3.gf2_ir_certificate import certify_gf2_ir
from bootstrap.s3.gf2_certified_native import compile_certified_gf2_native

result = compile_source(
    source_text, optimization=OptimizationLevel.O1,
    predictive_exact=False,
)
ir, _ = result.require_ordinary_artifacts()
certificate = certify_gf2_ir(ir, "update", width=8)

# No native compilation unless the exact source IR certificate is valid.
with compile_certified_gf2_native(
    ir, certificate, fixed_generations=1_000_000,
    enable_experimental=True,
) as kernel:
    output = kernel.run(state=173)
    print(output)
    print(kernel.manifest)
\`\`\`

### Compiler flow

\`\`\`text
Original user S3 source
  → S3 compilation into IR
  → restricted deterministic V10.1 GF(2) IR certificate
  → certificate binding revalidated against original IR
  → composition to A**N for the chosen horizon N
  → auto-generated S3 source from the proven GF(2) output columns
  → compile_source(predictive_exact=False)
  → S3 x86-64 backend emits assembly
  → GCC assembler/linker creates ELF .so
  → deterministic native-vs-proof smoke comparisons
  → opt-in checked API (revalidates original certificate on every run)
\`\`\`

### Security and proof contract

The verifier accepts only the V10.1 restricted pure IR subset: a single
i64 input and return, width 1..32, straight-line, pure bitwise
operations and private scalar locals that the checker can symbolically
evaluate. This proves the *restricted IR-level mathematical transform*,
assuming the checker and the documented builtin semantics are correct.

The generator specializes **one chosen nonnegative integer horizon N**.
At runtime it accepts only integer states in 0 <= state < 2**width.
It does not expose raw generated .so functions through the safe checked
API; direct access to private Python internals is out of scope.

Both generation count and the original certificate are checked BEFORE
compilation. Proof is checked again on every public invocation; forged
certificates, wrong-width inputs, source IR changes, and use without
\`enable_experimental=True\` are rejected.

A manifest binds the source IR/certificate, fixed N, generated S3 source,
emitted S3 assembly, produced .so SHA-256, count of deterministic native
smoke checks and observed cold build time. The smoke test independently
executes the compiled native output and compares against the
certificate-gated Python reference on boundary/basis/structured states.
This detects bounded native codegen errors, not all possible machine-code
defects. The x86-64 backend and compiler remain part of the trusted
computing base.

### Mathematical cost model

For W<=32 and a fixed horizon N, the producer computes A^N using
binary matrix squaring with O(log N) squaring rounds, and then emits a
straight-line native function whose runtime bitwise/scalar operations
depend on W, not N. Each *distinct* horizon requires a distinct
specialization/build. Output code is O(W) source expressions and actual
assembly size depends on compiler decisions.

**Do not claim universal O(1) end-to-end for variable N.**
Proof checking, cold compilation, binary loading and specialization
are real costs. Native warm call time depends on output width and
architecture. No best-known-algorithm or unprecedented-complexity
claim is made from this experiment.

### Tests and independent checks

- \`tests/test_s3_v10_gf2_independent_audit.py\`: internal independent
  adversarial/differential audit suite, including exhaustive small width
  state spaces, generated new linear functions, nonlinearity controls,
  deliberately changed IR, wrong function/width and forged certificates.
- \`tests/test_s3_v10_gf2_native_specialization.py\`: actual native
  S3 x86-64 compilation for W=8 and W=16 and N in
  {0,7,13,17,31,1000000}, parity with independently executed S3 IR for
  bounded horizons, certificate-gated Python fast-forward for large N,
  all 256 input states at W=8, random/adversarial W=16 inputs,
  no-opt-in refusal, invalid N, certificate/source tampering and
  no default compile behavior changes.
- Existing V10.1 native parity and earlier GF(2) regression suite also
  exercise native code paths.

The "independent" audit means a separately authored tester that uses
S3's IR executor as an external semantics oracle; **it is not an audit
by a third party or independent formal verification of the checker**.

### GO / NO-GO decision

**GO:** fixed-horizon, restricted GF(2), proof-gated native
specialization as an experimental API.

**NO-GO:** automatic compiler promotion, general S3 programs,
unknown/dynamic input horizon in one binary, S3 codegen formal
verification, general numerical/algorithmic invention, or
production deployment.

The V10 rare nonlinear branch fails closed in the original V10.1
source-aware certificate checker. Random BLR tests are never used to
justify exact compilation.

### Next gates (do not repeat the old V6-V9 loop)

1. Independent external review or SMT/machine-checked proof of the IR
   certificate checker and source/builtin semantics.
2. Extend checker to structured loops/conditional paths only with
   explicit, independently checked invariants.
3. Build a dynamic-N S3-native GF(2) runtime that accepts a
   revalidated certificate plus a variable step count, with a
   strict fallback policy. Compare **same algorithm** against
   specialist cyclic polynomial methods rather than naive N-step loops.
4. Add end-to-end amortized break-even benchmarks including discovery,
   proof, specialization, cold compile, DLL loading, runtime and memory.
5. Only after soundness review, propose an opt-in native IR pass.

Windows remains powered on; Compact and DOOM stay frozen; Draft PR only.
