# S3 V10 — Source-aware GF(2) linearity certification (experimental)

## Implemented

New optional verifier: \`bootstrap/s3/gf2_ir_certificate.py\`.

Purpose: replace the unsound black-box linearity assumption in the V10
research prototype with a **deterministic structural proof for a limited S3
IR subset**. The verifier reads the *actual IR emitted from S3 source*;
there is no rule-number recognizer, probabilistic oracle testing or lookup
table of named cellular automata.

Use:

\`\`\`python
from bootstrap.s3.pipeline import compile_source, OptimizationLevel
from bootstrap.s3.gf2_ir_certificate import (
    certify_gf2_ir, verify_gf2_certificate,
    certified_gf2_fast_forward,
)

compiled = compile_source(s3_source, optimization=OptimizationLevel.O1,
                          predictive_exact=False)
ir, _ = compiled.require_ordinary_artifacts()
cert = certify_gf2_ir(ir, function="update", width=8)
assert verify_gf2_certificate(ir, cert)
result = certified_gf2_fast_forward(ir, cert, state=5, generations=1000000)
\`\`\`

**No production compiler optimization pass or default was activated.**
\`certified_gf2_fast_forward\` is a Python opt-in reference, not native S3
lowering. Its proof is rederived from the presented IR on every call.

## Certification scope and derivation

Allowed:
- One i64 state input in 0 <= state < 2**W, with 1 <= W <= 32.
- One i64 result, guaranteed to stay within W bits.
- Single basic block without dynamic branches or loops.
- Pure i64 builtin XOR; AND by a constant mask; logical shifts with
  statically known in-range counts; OR only where the possible output bit
  supports of the arguments are disjoint.
- S3 private local mutable i64 scalar slots (length=1), with exact
  constant index zero and no address escape.
- Zero/constant intermediate values and register copies.

All accepted expressions are represented symbolically as

    f(x) = b XOR Σ_i (x_i * column_i)  over GF(2)^64.

Every accepted operation preserves this affine representation exactly under
the S3 64-bit bitwise builtin contract. A final f(0)=0 check rejects
nonzero affine offsets; the final output bit-width check rejects overflow
outside W. This is **a structural argument for all 2**W possible
input states of the restricted accepted IR**, not an empirical inference
from basis samples. Correctness of the verifier implementation remains part
of the trusted code base; no independent machine-checked meta-proof is
claimed.

Fail-closed, including:
- Conditional branches, loops, unknown/indirect/external calls,
  arithmetic and non-bitwise operations.
- Input-dependent AND, OR with overlapping potential support,
  dynamic shifts, references, escaped or non-scalar memory.
- Multiple parameters, non-i64 output, unsupported domains, and
  malformed or modified IR.

Certificates bind function name, W, columns, a SHA-256 of the serialized
target function's IR and a separate deterministic certificate identifier.
\`verify_gf2_certificate\` **rederives** the accepted matrix from the IR,
rather than trusting fields stored in a manifest. Tampering and IR mismatch
are rejected.

## Tested

- \`tests/test_s3_v10_gf2_ir_certificate.py\`: deterministic proof and
  negative cases, including the rare conditional nonlinearity from V10,
  unproven input-dependent AND, affine offset, arithmetic, dynamic
  unsupported parameters, width leaks and forged certificates.
- \`tests/test_s3_v10_gf2_native_certificate.py\`: independent execution
  of genuine S3 x86-64 machine code (S3-generated assembly linked by GCC),
  compared with the proof-gated fast-forward for accepted W=8 and W=16
  S3 functions, plus long-horizon semigroup checks.

The finite runtime comparisons are corroboration of the implementation,
not the mathematical basis of the certificate.

## Scientific GO / NO-GO

GO for experimental **restricted structural IR certificate**.

NO-GO for automated production promotion: programs with loops, helper
calls, larger buffers, dynamic state layouts or other unsupported IR are
not certified. No theorem about *arbitrary* S3 code, no source-level
cross-module proof, no independent meta-verifier and no source-to-source
native S3 optimization transformation is claimed.

V10's rare nonlinear black-box counterexample **cannot** produce a
certificate through this checker because its conditional CFG is
unsupported. This prevents that particular unsafe promotion pathway.

## Next stage

1. Define and prove restricted branch/loop invariants without allowing
   unproven GF(2) assumptions.
2. Independently review proof soundness and implement negative mutation
   testing of IR certificates and bitwise semantics.
3. Only after that, add an opt-in compiler lowering consuming a
   *revalidated* certificate; compare generated native S3 and GCC against
   independent specialist baselines and cold compilation costs.
4. Remain willing to reject unsupported algorithms.

Keep S3 Compact and DOOM frozen. Never automatically shut down,
restart, sleep or hibernate Windows. Publish Draft PRs, not merges.
